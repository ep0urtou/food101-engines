const $ = (id) => document.getElementById(id);
export function photoControls(change, fail) {
  const image = $("image"),
    camera = $("camera"),
    video = camera.querySelector("video");
  let stream,
    serial = 0,
    url;
  const stop = () => {
    serial++;
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
  };
  camera.onclose = stop;
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && camera.open) camera.close();
  });
  addEventListener("pagehide", stop);
  async function show(file) {
    const next = file ? URL.createObjectURL(file) : "pizza.webp";
    const pending = new Image();
    pending.src = next;
    try {
      await pending.decode();
      if (url) URL.revokeObjectURL(url);
      url = file ? next : null;
      image.src = next;
      image.alt = file
        ? "Photo sélectionnée"
        : "Pizza à la mozzarella et au basilic";
      $("reset").hidden = !file;
      change();
    } catch {
      if (file) URL.revokeObjectURL(next);
      fail("Cette photo est illisible. Essayez un fichier JPEG, PNG ou WebP.");
    }
  }
  $("reset").onclick = () => show();
  $("import").onclick = () => $("file").click();
  for (const id of ["file", "shot"])
    $(id).onchange = (e) => {
      const f = e.target.files[0];
      e.target.value = "";
      if (f) show(f);
    };
  $("photo").onclick = async () => {
    if (!navigator.mediaDevices?.getUserMedia) return $("shot").click();
    const token = ++serial;
    $("capture").disabled = true;
    camera.showModal();
    try {
      const feed = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
      if (serial !== token || !camera.open) {
        feed.getTracks().forEach((t) => t.stop());
        return;
      }
      stream = feed;
      video.srcObject = feed;
      await video.play();
      if (token === serial) $("capture").disabled = false;
    } catch {
      if (serial === token) {
        camera.close();
        fail("Caméra indisponible. Autorisez-la ou importez une photo.");
      }
    }
  };
  $("capture").onclick = () => {
    const canvas = document.createElement("canvas");
    const size = Math.min(video.videoWidth, video.videoHeight);
    canvas.width = canvas.height = Math.min(1280, size);
    canvas
      .getContext("2d")
      .drawImage(
        video,
        (video.videoWidth - size) / 2,
        (video.videoHeight - size) / 2,
        size,
        size,
        0,
        0,
        canvas.width,
        canvas.height,
      );
    camera.close();
    canvas.toBlob(
      (file) => (file ? show(file) : fail("Photo indisponible.")),
      "image/jpeg",
      0.94,
    );
  };
}
export async function pixels() {
  const photo = $("image");
  await photo.decode();
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 224;
  const ctx = canvas.getContext("2d", { alpha: false });
  const w = photo.naturalWidth,
    h = photo.naturalHeight,
    s = Math.min(w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(photo, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  return ctx.getImageData(0, 0, 224, 224).data;
}
