export default function render({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector("section");
  if (!root.camera) root.camera = mount(root);
  root.camera.update(data, setTriggerValue);
  return () => {
    // A renderer update can reuse the video node. Only release it on removal.
    queueMicrotask(() => { if (!root.isConnected) root.camera?.dispose(); });
  };
}

function mount(root) {
  const find = selector => root.querySelector(selector);
  const video = find("video"), toggle = find(".toggle"), preview = find(".preview");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  let send, interval, stream, token, seq, pending, timer, expiry, scene;
  const hint = "Kadrajda yalnızca siz olun. Başlamak için kameraya izin verin.";

  function status(title, message = "") {
    if (find("strong").textContent !== title) find("strong").textContent = title;
    find(".message").textContent = message;
    find(".box").hidden = find(".second").hidden = preview.hidden = true;
    scene = null;
  }

  function stop(message = hint, notify = true) {
    const wasOpen = !!stream;
    token = pending = null;
    clearTimeout(timer);
    clearTimeout(expiry);
    stream?.getTracks().forEach(track => track.stop());
    stream = video.srcObject = null;
    canvas.width = canvas.height = 0;
    find(".idle").hidden = false;
    find(".badge").hidden = true;
    toggle.textContent = "Kamerayı aç";
    toggle.classList.remove("stop");
    status("Canlı kamera", message);
    if (notify && wasOpen) send("frame", false);
  }

  function resize() {
    if (!video.videoWidth) return;
    const view = find(".view");
    const scale = Math.min(view.clientWidth / video.videoWidth, view.clientHeight / video.videoHeight);
    find(".mirror").style.width = video.videoWidth * scale + "px";
    find(".mirror").style.height = video.videoHeight * scale + "px";
  }

  function capture() {
    if (!stream || !root.isConnected || document.hidden) return stop(hint, false);
    if (video.readyState < 2 || !video.videoWidth) {
      timer = setTimeout(capture, 200);
      return;
    }
    const scale = Math.min(1, 720 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    // Wait for the current prediction before sampling again on a slow connection.
    pending = performance.now();
    send("frame", {stream:token, seq:++seq, jpeg:canvas.toDataURL("image/jpeg", .9).split(",")[1]});
    timer = setTimeout(() => stop("Sunucu yanıt vermedi. Bağlantınızı kontrol edip tekrar deneyin."), 15000);
  }

  async function start() {
    if (!navigator.mediaDevices?.getUserMedia)
      return status("Kamera kullanılamıyor", "Sayfayı HTTPS üzerinden açın veya Fotoğraf bölümünü kullanın.");
    const id = token = crypto.randomUUID();
    seq = 0;
    toggle.textContent = "Vazgeç";
    toggle.classList.add("stop");
    status("İzin bekleniyor", "Tarayıcıda kamera erişimine izin verin.");
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        audio:false, video:{facingMode:"user", width:{ideal:960}, height:{ideal:720}}
      });
      if (token !== id || !root.isConnected || document.hidden) {
        media.getTracks().forEach(track => track.stop());
        return;
      }
      stream = video.srcObject = media;
      media.getVideoTracks()[0].onended = () => {
        if (token === id) stop("Kamera bağlantısı kesildi. Tekrar açabilirsiniz.");
      };
      await video.play();
      if (token !== id) return;
      resize();
      find(".idle").hidden = true;
      find(".badge").hidden = false;
      toggle.textContent = "Kamerayı kapat";
      status("Yüz aranıyor", "İlk analiz birkaç saniye sürebilir.");
      capture();
    } catch (error) {
      if (token === id) stop({
        NotAllowedError:"Kamera izni verilmedi. Site izinlerini kontrol edin veya Fotoğraf bölümünü kullanın.",
        NotFoundError:"Kamera bulunamadı. Fotoğraf veya Örnek bölümünü kullanabilirsiniz.",
        NotReadableError:"Kamerayı kullanan diğer uygulamaları kapatıp tekrar deneyin."
      }[error.name] || "Kamera açılamadı. Fotoğraf bölümünü kullanabilirsiniz.");
    }
  }

  function update(data, trigger) {
    send = trigger;
    interval = data.interval;
    if (!stream || data.stream !== token || data.seq !== seq) return;
    if (pending !== null) {
      const elapsed = performance.now() - pending;
      pending = null;
      clearTimeout(timer);
      clearTimeout(expiry);
      timer = setTimeout(capture, Math.max(0, interval - elapsed));
      if (elapsed > 1500) return status("Analiz sürüyor", "Yeni kare bekleniyor.");
      expiry = setTimeout(() => status("Analiz sürüyor", "Yeni kare bekleniyor."), 2000);
    } else if (!scene) return;
    if (data.message) return status("Yüz aranıyor", data.message);
    let message = "Tutarlı bir tahmin için birkaç kare bekleniyor.";
    if (data.confirmed) {
      if (!data.scene) message = "Bu ifade için ışık önerisi yok.";
      else if (data.scene === data.active) message = data.active + " modu etkin.";
      else if (data.scene === data.preview) message = "Önizleme açık. Yukarıdan onaylayabilirsiniz.";
      else message = "";
    }
    status((data.confirmed ? "" : "Olası ifade · ") + data.name, message);
    const [x, y, w, h] = data.face.map(value => value * 100 + "%");
    Object.assign(find(".box").style, {left:x, top:y, width:w, height:h});
    find(".box").hidden = find(".second").hidden = false;
    find(".second").textContent = "İkinci tahmin · " + data.second;
    scene = data.scene;
    if (scene && !message) {
      preview.textContent = scene + " modunu önizle";
      preview.hidden = false;
    }
  }

  const hide = () => { if (document.hidden && token) stop(); };
  const leave = () => stop(hint, false);
  const observer = new ResizeObserver(resize);
  observer.observe(find(".view"));
  video.onresize = resize;
  toggle.onclick = () => token ? stop() : start();
  preview.onclick = () => { if (scene) send("preview", scene); };
  document.addEventListener("visibilitychange", hide);
  window.addEventListener("pagehide", leave);
  stop(hint, false);
  return { update, dispose() {
    leave();
    observer.disconnect();
    document.removeEventListener("visibilitychange", hide);
    window.removeEventListener("pagehide", leave);
    delete root.camera;
  }};
}
