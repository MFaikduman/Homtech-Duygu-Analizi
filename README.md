# HOMTECH EmotionAI

BİL4011 projesinin [Streamlit sürümü](https://homtech.streamlit.app/). Sunum, etkileşimli hata matrisi, canlı kamera, tek kare çekimi, fotoğraf analizi ve ışık önizlemesi içerir.

**Aydınlatma** ekranında **Kamerayı aç** düğmesine basıp kamera izni verin. Kadrajda tek kişi olmalı. Kamera için HTTPS veya localhost gerekir. Tarayıcı sesi almaz. Görüntüyü aynalı gösterir ve en fazla yarım saniyede bir orijinal yönde bir kareyi sunucuya gönderir. Uygulama kareleri dosyaya yazmaz. Sekmeyi gizlemek veya **Kamerayı kapat** düğmesine basmak akışı durdurur. **Kareyi çek** düğmesi görüntüyü sabitleyip tekrar analiz eder.

Masaüstündeki `LiveConsensus` son üç karenin puanlarını ağırlıklı olarak birleştirir. Işık önerisi için iki saniyelik aralıkta en az bir saniyeye yayılan üç tutarlı ve yeterince belirgin tahmin gerekir. **Önizle** ile ışığı deneyip **Onayla ve uygula** veya **Reddet** düğmesini seçin.

**BİL4011 Sunumu** sekmesinden 8–10. sayfalardaki etkileşimli matrise ulaşabilirsiniz. Son sayfada **Demoya geç** ile kameraya dönün.

Python 3.12 ile depo kökünde çalıştırın.

```sh
python -m pip install -r web/requirements.txt
python -m streamlit run web/app.py
```

Uygulama giriş dosyası `web/app.py`. YuNet yüz konumunu bulur. HOG, PCA ve RBF SVM yedi yüz ifadesini ayırır. Tahmin, kişinin duygu durumuna ilişkin kesin bir yargı vermez. Fotoğraf sunucuda işlenir. Uygulama fotoğrafı dosyaya kaydetmez. Hazır örnekler için üretilen sentetik portreleri model her seçimde analiz eder. Bunlar eğitim veya test verisine dahil değildir. Veri setinin fotoğrafları dağıtılmaz.

Veri kaynağı: S. Li, W. Deng ve J. Du, *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*, CVPR 2017. [RAF-DB](http://whdeng.cn/RAF/model1.html).

YuNet ağı [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) üzerinden alınmıştır. Lisans metni `src/homtech/ml/YuNet-LICENSE.txt` dosyasındadır.
