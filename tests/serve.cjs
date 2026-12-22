const http = require("node:http"),
  path = require("node:path"),
  fs = require("node:fs");
module.exports = async function serve() {
  const base = path.resolve(__dirname, "../dist");
  const headers = Object.fromEntries(
    fs
      .readFileSync(path.join(base, "_headers"), "utf8")
      .trim()
      .split("\n")
      .slice(1)
      .map((l) => [
        l.trim().split(": ")[0],
        l.trim().split(": ").slice(1).join(": "),
      ]),
  );
  const server = http.createServer((req, res) => {
    const key = new URL(req.url, "http://localhost").pathname;
    const file = path.resolve(base, "." + (key === "/" ? "/index.html" : key));
    if (
      !file.startsWith(base + path.sep) ||
      !fs.existsSync(file) ||
      !fs.statSync(file).isFile()
    )
      return res.writeHead(404).end();
    res.writeHead(200, {
      ...headers,
      "Content-Type":
        {
          html: "text/html; charset=utf-8",
          mjs: "text/javascript",
          css: "text/css",
          svg: "image/svg+xml",
          webp: "image/webp",
          wasm: "application/wasm",
          json: "application/json",
          ttf: "font/ttf",
          woff2: "font/woff2",
        }[file.split(".").pop()] || "application/octet-stream",
    });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: "http://127.0.0.1:" + server.address().port + "/",
    close: () => server.close(),
  };
};
