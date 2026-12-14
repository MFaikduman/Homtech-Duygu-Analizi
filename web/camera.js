export default function render({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector("#workspace");
  if (!root.ui && data.workspace) root.ui = mount(root, data.workspace);
  if (!root.ui) { setTriggerValue("frame", false); return; }
  root.ui.update(data, setTriggerValue);
  return () => queueMicrotask(() => { if (!root.isConnected) root.ui?.dispose(); });
}

function mount(root, config) {
  const $ = s => root.querySelector(s);
  const {paths, scenes, expressions, examples, interval} = config;
  const icon = name => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 24 24");
    svg.setAttribute("aria-hidden","true");
    svg.innerHTML = '<g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' +
      (expressions[name] ? '<circle cx="12" cy="12" r="10"/>' : '') + '<path d="' + paths[name] + '"/></g>';
    return svg;
  };
  root.querySelectorAll("[data-icon]").forEach(el => el.prepend(icon(el.dataset.icon)));
  const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const media = $(".media"), view = $(".view"), box = $(".box"), toggle = $("#toggle");
  const input = $("input"), sample = $(".sample");
  let send, stream, token, seq, sent, timer, expiry, stillId = 0, drag, captureMode;
  let active = 0, manual = null, pending = null, staged = false, handled = null;

  // Keep manual previews independent of a suggestion until the user approves it.
  $(".interior").style.backgroundImage = "url(data:image/jpeg;base64," + config.room + ")";
  const cards = scenes.map((scene, i) => {
    const button = document.createElement("button");
    button.innerHTML = '<span><b></b><small></small></span><span class="mark"></span>';
    button.querySelector("b").textContent = scene.title;
    button.querySelector("small").textContent = scene.purpose;
    button.prepend(icon(["sun","sunset","moon","focus"][i]));
    button.title = scene.settings;
    button.onclick = () => { manual = i === active ? null : i; staged = false; room(); };
    $(".modes").append(button);
    return button;
  });
  function room() {
    const preview = staged ? pending : manual;
    const scene = scenes[preview ?? active], b = scene.brightness;
    $("#modeStatus").textContent = preview == null ? "ETKİN MOD" : "ÖNİZLEME";
    $("#modeName").textContent = scene.title;
    $("#settings").textContent = scene.settings;
    $(".interior").style.backgroundColor = scene.color + "73";
    $(".glow").style.backgroundColor = (b < 55 ? "#170c04" : scene.color) +
      Math.round(b < 55 ? (55-b)*4 : (b-55)*2).toString(16).padStart(2,"0");
    $(".cool").style.backgroundColor = "rgba(184,218,255," + Math.max(0,(b-68)*4/255) + ")";
    $(".manual").hidden = manual === null;
    $("#preview").setAttribute("aria-pressed", staged);
    cards.forEach((card,i) => {
      card.className = i === active ? "active" : i === manual ? "selected" : "";
      card.setAttribute("aria-pressed", i === active);
      const mark = card.querySelector(".mark");
      mark.hidden = !card.className;
      mark.replaceChildren(icon(i === active ? "check" : "eye"));
    });
  }
  $("#cancel").onclick = () => { manual = null; room(); };
  $("#apply").onclick = () => {
    active = manual; manual = null;
    if (active === pending) complete(true);
    room();
  };
  $("#preview").onclick = () => { staged = !staged; manual = null; room(); };
  $("#approve").onclick = () => { active = pending; manual = null; complete(true); room(); };
  $("#reject").onclick = () => complete(false);
  function complete(approved) {
    handled = pending;
    const title = scenes[active].title;
    if (approved) decision("Onaylandı",title,"Ev modu önizlemede uygulandı.",null,"green");
    else decision("Reddedildi","Öneri reddedildi","Etkin mod · " + title);
  }
  function decision(status, title, detail, mode = null, tone = "") {
    if (pending !== mode && staged) { staged = false; room(); }
    pending = mode;
    $(".status").hidden = !status;
    $("#decisionStatus").textContent = status;
    $("#decisionStatus").dataset.tone = tone;
    $("#decisionTitle").textContent = title;
    $("#decisionTitle").hidden = !title;
    $("#detail").textContent = detail;
    $(".actions").hidden = $(".swatch").hidden = $("#proposal").hidden = mode === null;
    if (mode !== null) $(".swatch").style.backgroundColor = scenes[mode].color;
  }
  function rank(first="", second="") {
    $(".ranking").hidden = !first;
    if ($("#first").textContent !== first) $("#first").textContent = first;
    $("#second").textContent = second ? "İkinci tahmin · " + second : "";
  }
  function badge(message="") {
    $(".badge").hidden = !message;
    $(".badge").textContent = message;
  }
  function wait(title="", message="Bir fotoğraf seçin veya kamerayı açın. Önerilen ışık modunu önce odada deneyebilir, ardından onaylayabilirsiniz.") {
    handled = null;
    box.hidden = true;
    rank(title); badge(title);
    decision("", "", message);
  }
  function bounds([x,y,w,h]) {
    const pct = n => (100*n)+"%";
    Object.assign(box.style,{left:pct(x),top:pct(y),width:pct(w),height:pct(h)});
    box.hidden = false;
  }
  function result(data, live=false) {
    if (data.message) {
      wait(live ? "Yüz aranıyor" : "Sonuç yok", data.message);
      if (data.select && !live) {
        media.classList.add("selecting");
        rank("Yüzü seç"); badge("Yüzü seç");
        decision("El ile seçim","Yüzü çerçevele",data.message + " Yüzün etrafında bir dikdörtgen çizin.");
      }
      return;
    }
    badge();
    if (data.face) bounds(data.face);
    const {name, mode} = expressions[data.label];
    rank((data.confirmed ? "" : "Olası ifade: ") + name, expressions[data.second]?.name || data.second);
    if (!data.confirmed) {
      if (live && !data.uncertain) decision("Canlı analiz","Öneri yok","Işık önerisi için aynı ifadenin birkaç karede görülmesi gerekir.");
      else decision(data.close ? "Yakın çekim" : "Düşük güven","Öneri yok",
        data.close ? "Yakın kırpılmış fotoğraf yalnızca ifade tahmini için kullanıldı." : "Tahmin skoru ışık önerisi eşiğinin altında.");
    } else if (mode === null) {
      handled = null;
      decision("Öneri yok","Mod değişikliği yok","Bu ifade için ev modu önerilmiyor.");
    } else if (handled !== mode) {
      handled = null;
      decision("Onay bekliyor",scenes[mode].title,(live ? name + " tahmini  •  " : "") + scenes[mode].settings,mode,"accent");
    }
  }
  const buttons = examples.map(key => {
    const b = document.createElement("button");
    b.append(icon(key),expressions[key].name);
    b.onclick = () => {
      reset();
      b.setAttribute("aria-pressed",true);
      $("#source").textContent = "Hazır örnek";
      wait("Analiz ediliyor", "Örnek yüz inceleniyor.");
      send("still", {id:stillId, example:key});
      timer = setTimeout(()=>wait("Sonuç yok","Sunucu yanıt vermedi. Tekrar deneyin."),20000);
    };
    $(".examples").append(b);
    return b;
  });
  function controls() {
    $("#upload").hidden = !!token;
    $("#snap").hidden = !stream;
    $("#toggle span").textContent = stream ? "Kamerayı kapat" : token ? "Vazgeç" : "Kamerayı aç";
    buttons.forEach(b => b.disabled = !!token);
  }
  function release() {
    clearTimeout(timer); clearTimeout(expiry);
    token = sent = null;
    stream?.getTracks().forEach(track => track.stop());
    stream = video.srcObject = null;
    controls();
  }
  function reset(source="", message) {
    ++stillId;
    drag = null;
    release();
    canvas.width = canvas.height = 0;
    media.hidden = sample.hidden = $("#clear").hidden = true;
    media.className = "media";
    $(".empty").hidden = false;
    $("#source").textContent = source;
    buttons.forEach(b => b.setAttribute("aria-pressed", false));
    wait("", message);
  }
  function stop(message, notify=true) {
    const opened = !!stream;
    reset("Kamera kapalı",message);
    if (opened && notify) send("frame",false);
  }
  function resize() {
    const [w,h] = stream ? [video.videoWidth,video.videoHeight] : [canvas.width,canvas.height];
    if (!w || !h) return;
    const scale = Math.min(view.clientWidth/w,view.clientHeight/h);
    media.style.width = w*scale+"px";
    media.style.height = h*scale+"px";
  }
  function draw(image,w,h) {
    const scale = Math.min(1,720/Math.max(w,h));
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
    ctx.drawImage(image,0,0,canvas.width,canvas.height);
  }
  function submit(region=null) {
    media.classList.remove("selecting");
    wait("Analiz ediliyor","İfade tahmini hazırlanıyor.");
    send("still",{id:++stillId, image:canvas.toDataURL("image/png").split(",")[1],camera:captureMode,region});
    timer = setTimeout(()=>wait("Sonuç yok","Sunucu yanıt vermedi. Yeniden deneyin."),20000);
  }
  function showStill(captured) {
    captureMode = captured;
    release();
    video.hidden = $(".empty").hidden = true;
    media.hidden = canvas.hidden = $("#clear").hidden = false;
    media.classList.toggle("mirror",captured);
    $("#source").textContent = captured ? "Kamera karesi" : "Fotoğraf";
    resize();
    submit();
  }
  async function upload(file) {
    if (!file || token) return;
    reset("Fotoğraf");
    const id = stillId;
    if (file.size > 10*1024*1024 || !/^image\/(jpeg|png|webp|bmp)$/.test(file.type))
      return wait("Sonuç yok","10 MB altında bir JPG, PNG, BMP veya WebP dosyası seçin.");
    try {
      const bitmap = await createImageBitmap(file);
      try {
        if (id !== stillId) return;
        if (bitmap.width * bitmap.height > 32000000) throw Error();
        draw(bitmap,bitmap.width,bitmap.height);
        showStill(false);
      } finally { bitmap.close(); }
    } catch { if (id === stillId) reset("Fotoğraf","Fotoğraf açılamadı. Daha küçük bir fotoğraf seçin."); }
  }
  $("#upload").onclick = $(".empty").onclick = () => { if(!token) input.click(); };
  $("#clear").onclick = () => reset();
  input.onchange = () => { upload(input.files[0]); input.value = ""; };
  view.ondragover = e => { e.preventDefault(); if(!token) view.classList.add("drag"); };
  view.ondragleave = () => view.classList.remove("drag");
  view.ondrop = e => { e.preventDefault(); view.classList.remove("drag"); upload(e.dataTransfer.files[0]); };
  const point = e => {
    const rect = media.getBoundingClientRect();
    const clamp = n => Math.max(0, Math.min(1,n));
    const x = clamp((e.clientX-rect.left)/rect.width);
    return [captureMode ? 1-x : x, clamp((e.clientY-rect.top)/rect.height)];
  };
  media.onpointerdown = e => {
    if (!media.classList.contains("selecting")) return;
    drag = point(e); media.setPointerCapture(e.pointerId);
  };
  function region(e) {
    const [x,y] = point(e);
    return [Math.min(x,drag[0]),Math.min(y,drag[1]),Math.abs(x-drag[0]),Math.abs(y-drag[1])];
  }
  media.onpointermove = e => { if (drag) bounds(region(e)); };
  media.onpointercancel = () => { drag = null; };
  media.onpointerup = e => {
    if(!drag) return;
    const area = region(e); drag = null;
    if (Math.min(area[2]*canvas.width,area[3]*canvas.height) >= 12) submit(area);
  };

  function capture() {
    if (!stream || !root.isConnected || document.hidden) return stop(undefined,false);
    if (video.readyState < 2 || !video.videoWidth) {
      timer = setTimeout(capture,200);
      return;
    }
    draw(video,video.videoWidth,video.videoHeight);
    sent = performance.now();
    send("frame",{stream:token,seq:++seq,jpeg:canvas.toDataURL("image/jpeg",.9).split(",")[1]});
    timer = setTimeout(()=>stop("Sunucu yanıt vermedi. Bağlantınızı kontrol edip tekrar deneyin."),15000);
  }
  async function start() {
    reset("Kamera açılıyor");
    if (!navigator.mediaDevices?.getUserMedia)
      return stop("Kamera kullanılamıyor. Sayfayı HTTPS üzerinden açın veya bir fotoğraf seçin.");
    const id = token = crypto.randomUUID();
    seq = 0;
    controls();
    wait("Kamera açılıyor","Kamera erişimine izin verin. Kadrajda yalnızca siz olun. Görüntüler sunucuda analiz edilir ve dosyaya kaydedilmez.");
    try {
      const feed = await navigator.mediaDevices.getUserMedia({
        audio:false, video:{facingMode:"user",width:{ideal:960},height:{ideal:720}}
      });
      if (token !== id || !root.isConnected || document.hidden) {
        feed.getTracks().forEach(track=>track.stop());
        return;
      }
      stream = video.srcObject = feed;
      feed.getVideoTracks()[0].onended = () => { if (token === id) stop("Kamera bağlantısı kesildi."); };
      video.hidden = false;
      canvas.hidden = true;
      await video.play();
      if (token !== id) return;
      controls();
      $(".empty").hidden = true;
      media.hidden = false;
      media.classList.add("mirror");
      resize();
      $("#source").textContent = "Canlı kamera";
      wait("Yüz aranıyor","İlk analiz birkaç saniye sürebilir.");
      capture();
    } catch (err) {
      if (token === id) stop({
        NotAllowedError:"Kamera izni verilmedi. Tarayıcının site izinlerini kontrol edin.",
        NotFoundError:"Kamera bulunamadı. Fotoğraf yükleyebilir veya hazır örnekleri deneyebilirsiniz.",
        NotReadableError:"Kamerayı kullanan diğer uygulamaları kapatıp tekrar deneyin."
      }[err.name] || "Kamera açılamadı. Fotoğraf yükleyebilirsiniz.");
    }
  }
  toggle.onclick = () => token ? stop() : start();
  $("#snap").onclick = () => {
    if (!stream || !video.videoWidth) return;
    draw(video,video.videoWidth,video.videoHeight);
    showStill(true);
  };
  function update(data, trigger) {
    send = trigger;
    if (data.course) course.load(data.course);
    const frame = data.result;
    if (frame.id === stillId) {
      clearTimeout(timer);
      if (!frame.photo) return result(frame);
      const photo = new Image();
      photo.onload = () => {
        if (frame.id !== stillId) return;
        draw(photo,photo.naturalWidth,photo.naturalHeight);
        video.hidden = $(".empty").hidden = true;
        media.hidden = canvas.hidden = $("#clear").hidden = false;
        captureMode = false;
        $("#source").textContent = frame.origin;
        resize();
        result(frame);
      };
      photo.onerror = () => { if (frame.id === stillId) wait("Örnek açılamadı"); };
      photo.src = "data:image/png;base64," + frame.photo;
      return;
    }
    if (!stream || frame.stream !== token || frame.seq !== seq || sent === null) return;
    const age = performance.now()-sent;
    sent = null;
    clearTimeout(timer); clearTimeout(expiry);
    timer = setTimeout(capture,Math.max(0,interval-age));
    if (age > 1500) return wait("Analiz sürüyor","Yeni kare bekleniyor.");
    expiry = setTimeout(()=>wait("Analiz sürüyor","Yeni kare bekleniyor."),2000);
    result(frame,true);
  }
  const hide = () => { if (document.hidden && token) stop(); };
  const leave = () => { if (token) stop(undefined,false); };
  const observer = new ResizeObserver(resize);
  observer.observe(view);
  video.onresize = resize;
  document.addEventListener("visibilitychange",hide);
  window.addEventListener("pagehide",leave);
  const course = setupCourse($, expressions, () => send("course",true), () => {
    if (token) stop();
  });
  room();
  reset();
  return {update, dispose() {
    release();
    observer.disconnect();
    document.removeEventListener("visibilitychange",hide);
    window.removeEventListener("pagehide",leave);
    delete root.ui;
  }};
}
