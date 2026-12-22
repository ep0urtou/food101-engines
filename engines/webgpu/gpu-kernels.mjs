// Each item is four adjacent channels in NHWC order, except the planar camera input.
const header = `
struct Shape { pixels:u32, inputs:u32, outputs:u32, side:u32, stride:u32, kernel:u32 }
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
@group(0) @binding(3) var<storage,read> gates:array<vec4f>;
@group(0) @binding(4) var<storage,read> skip:array<vec4f>;
@group(0) @binding(5) var<uniform> s:Shape;
var<workgroup> hidden:array<f32,64>;
var<workgroup> sums:array<vec4f,64>;
fn sigmoid(t:vec4f)->vec4f {return 1.0/(1.0+exp(-t));}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_index) lane:u32,
        @builtin(workgroup_id) group:vec3u) {
`;

const spatial = (stem) => `
  let j=id.x;
  if (j>=s.pixels*s.outputs) {return;}
  let c=j%s.outputs;
  let p=j/s.outputs;
  let side=s.side/s.stride;
  let origin=vec2u(p%side,p/side)*s.stride-s.kernel/2u;
  var v=w[s.inputs*s.outputs+c];
  for(var r=0u;r<s.kernel;r++){
    for(var col=0u;col<s.kernel;col++){
      let pos=origin+vec2u(col,r);
      if(all(pos<vec2u(s.side))){
        let i=pos.y*s.side+pos.x;
        let k=r*s.kernel+col;
        ${
          stem
            ? `for(var ch=0u;ch<3u;ch++){
          let idx=ch*50176u+i;
          v+=x[idx/4u][idx%4u]*w[(ch*9u+k)*s.outputs+c];
        }`
            : "v+=x[i*s.outputs+c]*w[k*s.outputs+c];"
        }
      }
    }
  }
  y[j]=v*sigmoid(v);
`;

const pool = `
  let c=group.x;
  var acc=vec4f(0.0);
  for(var p=lane;p<s.pixels;p+=64u){acc+=x[p*s.outputs+c];}
  sums[lane]=acc;
  for(var halfSize=32u;halfSize>0u;halfSize/=2u){
    workgroupBarrier();
    if(lane<halfSize){sums[lane]+=sums[lane+halfSize];}
  }
  if(lane==0u){y[c]=sums[0]/f32(s.pixels);}
`;

// Reuse a weight tile for consecutive pixels. Gate, residual and activation stay in registers.
function pointwise(op, tile) {
  const each = (fn) => Array.from({ length: tile }, (_, i) => fn(i)).join("\n");
  const gated = op === "project" || op === "residual";
  return `
    let c=id.x%s.outputs;
    let p=id.x/s.outputs*${tile}u;
    if(p>=s.pixels){return;}
    let bias=w[s.inputs*4u*s.outputs+c];
    ${each((i) => `var v${i}=bias;`)}
    for(var k=0u;k<s.inputs;k++){
      let base=k*4u*s.outputs+c;
      let weights=mat4x4f(w[base],w[base+s.outputs],w[base+2u*s.outputs],w[base+3u*s.outputs]);
      ${each((i) => `v${i}+=weights*(x[(min(p+${i}u,s.pixels-1u))*s.inputs+k]${gated ? "*gates[k]" : ""});`)}
    }
    ${each((i) => {
      const v = "v" + i;
      const result =
        { silu: v + "*sigmoid(" + v + ")", residual: v + "+skip[j]" }[op] ?? v;
      return `if(p+${i}u<s.pixels){let j=(p+${i}u)*s.outputs+c;y[j]=${result};}`;
    })}
  `;
}

// One workgroup handles both excitation layers. Each lane computes one output
// channel so small bottlenecks still use parallel input reads.
const excite = `
  let lane4=lane/4u;
  let component=lane%4u;
  var r=0.0;
  if(lane<s.outputs*4u){
    for(var k=0u;k<s.inputs;k++){
      let i=4u*k*s.outputs+lane4;
      let v=x[k];
      r+=dot(v,vec4f(w[i][component],w[i+s.outputs][component],
        w[i+2u*s.outputs][component],w[i+3u*s.outputs][component]));
    }
    r+=w[4u*s.inputs*s.outputs+lane4][component];
  }
  hidden[lane]=r/(1.0+exp(-r));
  workgroupBarrier();
  for(var c=lane;c<s.inputs;c+=64u){
    var acc=gates[4u*s.outputs*s.inputs+c];
    for(var k=0u;k<4u*s.outputs;k++){
      acc+=gates[k*s.inputs+c]*hidden[k];
    }
    y[c]=sigmoid(acc);
  }
`;

export function shader(op, tile) {
  const body =
    op === "excite"
      ? excite
      : op === "pool"
        ? pool
        : op === "stem" || op === "depth"
          ? spatial(op === "stem")
          : pointwise(op, tile);
  return header + body + "}";
}
