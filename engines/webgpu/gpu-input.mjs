import { red, green, blue } from "./normalize.mjs";
import { detailFromMoments } from "./decision.mjs";

// A 224² image has 50,176 pixels. Even 50,176 × 255² fits in u32.
// Integer sums preserve the covered-lens check exactly at the threshold.
const code = `
@group(0) @binding(0) var image:texture_2d<f32>;
@group(0) @binding(1) var<storage,read> lookup:array<f32>;
@group(0) @binding(2) var<storage,read_write> inputPlanes:array<f32>;
@group(0) @binding(3) var<storage,read_write> moments:array<atomic<u32>,6>;
var<workgroup> sums:array<vec3u,64>;
var<workgroup> squares:array<vec3u,64>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  var s=vec3u(0);
  var q=vec3u(0);
  for(var k=0u;k<4u;k++){
    let i=id.x+k*12544u;
    let rgb=vec3u(round(textureLoad(image,vec2u(i%224u,i/224u),0).rgb*255.0));
    inputPlanes[i]=lookup[rgb.x];
    inputPlanes[i+50176u]=lookup[256u+rgb.y];
    inputPlanes[i+100352u]=lookup[512u+rgb.z];
    s+=rgb;
    q+=rgb*rgb;
  }
  sums[lane]=s;
  squares[lane]=q;
  for(var d=32u;d>0u;d/=2u){
    workgroupBarrier();
    if(lane<d){
      sums[lane]+=sums[lane+d];
      squares[lane]+=squares[lane+d];
    }
  }
  if(lane==0u){
    for(var c=0u;c<3u;c++){
      atomicAdd(&moments[c],sums[0][c]);
      atomicAdd(&moments[3u+c],squares[0][c]);
    }
  }
}`;

export async function gpuInput(device, input, upload) {
  const { TEXTURE_BINDING, COPY_DST, RENDER_ATTACHMENT } = GPUTextureUsage;
  const texture = device.createTexture({
    size: [224, 224],
    format: "rgba8unorm",
    usage: TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT,
  });
  const moments = device.createBuffer({
    size: 24,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
  const table = upload(Float32Array.of(...red, ...green, ...blue));
  const module = device.createShaderModule({ label: "camera", code });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
  const bindings = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      texture.createView(),
      { buffer: table },
      { buffer: input },
      { buffer: moments },
    ].map((resource, binding) => ({ binding, resource })),
  });
  return {
    copy(source) {
      device.queue.copyExternalImageToTexture(
        { source },
        { texture },
        [224, 224],
      );
    },
    encode(encoder) {
      encoder.clearBuffer(moments);
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(196);
      pass.end();
    },
    read(encoder, dst, offset) {
      encoder.copyBufferToBuffer(moments, 0, dst, offset, 24);
    },
    detailed(data, offset) {
      const u = new Uint32Array(data, offset, 6);
      return detailFromMoments(u.subarray(0, 3), u.subarray(3), 50176);
    },
  };
}
