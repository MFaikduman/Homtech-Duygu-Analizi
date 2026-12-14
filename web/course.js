function setupCourse($, expressions, request, stopCamera) {
  const deck = $(".deck"), image = $(".paper img"), dialog = $("dialog"), content = $("#dialogContent");
  let bundle, index = 0;
  function showCourse(enabled) {
    if (enabled) stopCamera();
    else if (deck.matches(":fullscreen")) document.exitFullscreen();
    deck.classList.remove("expanded");
    $("main").hidden = enabled;
    deck.hidden = !enabled;
    $("#course").setAttribute("aria-pressed",enabled);
    $("#light").setAttribute("aria-pressed",!enabled);
    if (enabled) {
      if (!bundle) request();
      deck.focus({preventScroll:true});
    }
  }
  $("#course").onclick = () => showCourse(true);
  $("#demo").onclick = $("#light").onclick = () => showCourse(false);
  function show(i) {
    if (!bundle) return;
    const {pages,topics,links} = bundle.content;
    if (i === topics.length) return showCourse(false);
    index = Math.max(0,Math.min(i,pages.length-1));
    image.src = pages[index];
    $("#page").textContent = (index+1)+" / "+pages.length;
    image.alt = $("#page").textContent + " · " + topics[index];
    Array.from($(".topics").children).forEach((b,k)=>b.setAttribute("aria-pressed",k===index));
    $("#code").hidden = !links[index];
    $("#matrix").hidden = !bundle.content.matrixTopics.includes(topics[index]);
    $("#prev").disabled = !index;
    $("#next").textContent = index === pages.length-1 ? "Demoya geç" : "İleri";
  }
  $("#prev").onclick = () => show(index-1);
  $("#next").onclick = () => show(index+1);
  image.onclick = e => show(index + (e.offsetX < image.width*.27 ? -1 : 1));
  deck.onkeydown = e => {
    if (dialog.open) return;
    const keys = {ArrowRight:index+1,PageDown:index+1,ArrowLeft:index-1,PageUp:index-1,Home:0,End:(bundle?.content.pages.length ?? 1)-1};
    if (Object.hasOwn(keys,e.key)) { e.preventDefault(); show(keys[e.key]); }
    if (e.key === "Escape") { deck.classList.remove("expanded"); fullText(); }
  };
  function fullText() {
    $("#full").textContent = deck.matches(":fullscreen,.expanded") ? "Tam ekrandan çık" : "Tam ekran";
  }
  $("#full").onclick = async () => {
    if (deck.matches(":fullscreen")) await document.exitFullscreen();
    else if (deck.classList.contains("expanded")) deck.classList.remove("expanded");
    else {
      try { await deck.requestFullscreen(); }
      catch { deck.classList.add("expanded"); }
    }
    fullText();
  };
  deck.onfullscreenchange = fullText;
  function open(title) {
    $("#dialogTitle").textContent = title;
    content.replaceChildren();
    dialog.showModal();
  }
  $("#close").onclick = () => dialog.close();
  function select(label,items) {
    const el = document.createElement("select");
    el.setAttribute("aria-label",label);
    for (const item of items) el.add(new Option(item,item));
    content.append(el);
    return el;
  }
  $("#code").onclick = () => {
    open("Kaynak kodu");
    const files = select("Kaynak dosya",bundle.content.links[index]);
    const pre = document.createElement("pre");
    content.append(pre);
    files.onchange = () => pre.textContent = bundle.content.snippets[files.value];
    files.onchange();
  };
  $("#matrix").onclick = () => {
    open("Karışıklık matrisi");
    const profile = select("Test profili",["Kamera hattı","Hizalı fotoğraf"]);
    const mode = select("Gösterim",["Satır yüzdesi","Örnek sayısı","Sınıf metrikleri"]);
    mode.selectedIndex = 1;
    const table = document.createElement("table"), detail = document.createElement("div");
    content.append(table,detail);
    function matrix() {
      const {classes,confusion_matrix: rows} = bundle.reports[profile.selectedIndex];
      const names = classes.map(key => expressions[key].name);
      const metrics = mode.selectedIndex === 2;
      const pct = n => "%" + (100*n).toLocaleString("tr-TR",{maximumFractionDigits:1});
      $("#dialogTitle").textContent = metrics ? "Sınıf metrikleri" : "Karışıklık matrisi";
      table.replaceChildren();
      const header = table.insertRow();
      const columns = metrics ? ["Gerçek ifade","Kesinlik","Duyarlılık","F1","Örnek"] : ["Gerçek ↓ / Tahmin →", ...names];
      columns.forEach(label => {const th = document.createElement("th"); th.textContent = label; header.append(th);});
      detail.textContent = metrics ? "" : "Satır gerçek ifadeyi, sütun tahmini gösterir. Bir hücreye dokunun.";
      rows.forEach((counts,i) => {
        const row = table.insertRow();
        row.insertCell().textContent = names[i];
        const sum = counts.reduce((a,b)=>a+b,0);
        if (metrics) {
          const column = rows.reduce((n,r)=>n+r[i],0);
          const p = counts[i]/column || 0, r = counts[i]/sum || 0;
          [pct(p),pct(r),pct(2*p*r/(p+r)||0),sum].forEach(v=>row.insertCell().textContent=v);
          return;
        }
        counts.forEach((n,j)=>{
          const b = document.createElement("button");
          const fraction = n/sum;
          b.textContent = mode.selectedIndex ? n : pct(fraction);
          b.style.backgroundColor = i === j ? "rgba(34,36,40," + (.22+fraction*.78) + ")"
            : "rgba(178,74,38," + Math.min(.46,.025+fraction*1.65) + ")";
          b.style.color = i === j && fraction > .50 ? "white" : "#202226";
          b.onclick = () => {
            const count = rows.reduce((total,r)=>total+r[j],0);
            detail.textContent = names[i] + " etiketli " + sum + " fotoğrafta model " + n + " kez " + names[j] +
              " dedi (" + pct(fraction) + "). " + (i === j ? "Bu sınıftaki " + count + " tahminin " + n + " tanesi doğru." : "Bu hücre yanlış tahminleri gösterir.");
          };
          row.insertCell().append(b);
        });
      });
    }
    profile.onchange = mode.onchange = matrix;
    matrix();
  };
  $("#download").onclick = () => {
    if (!bundle) return;
    open("Sunumu indir");
    for (const pdf of [true,false]) {
      const b = document.createElement("button");
      b.textContent = pdf ? "PDF" : "Çevrimdışı sunum";
      b.onclick = () => {
        const bytes = pdf ? Uint8Array.from(atob(bundle.pdf),c=>c.charCodeAt(0))
          : '<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0;background:#27292e">' +
          bundle.template.replace('id="ht-deck"','id="ht-deck" class="offline"').replace("/*DATA*/",()=>JSON.stringify(bundle.content).replaceAll("<","\\u003c")) + '</body></html>';
        const url = URL.createObjectURL(new Blob([bytes],{type:pdf?"application/pdf":"text/html"}));
        const a = document.createElement("a");
        a.href=url; a.download=pdf?"HOMTECH_EmotionAI_Proje_Sunumu.pdf":"HOMTECH_Sunum.html";
        a.click(); setTimeout(()=>URL.revokeObjectURL(url),30000);
      };
      content.append(b);
    }
  };
  return {load(data) {
    bundle = data;
    $(".topics").replaceChildren();
    bundle.content.topics.forEach((topic,i)=>{
      const b = document.createElement("button");
      b.textContent = String(i+1).padStart(2,"0")+"    "+topic;
      b.onclick = ()=>show(i);
      $(".topics").append(b);
    });
    $("#loading").hidden = true;
    image.hidden = false;
    show(index);
  }};
}
