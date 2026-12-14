# HOMTECH EmotionAI

BİL4011 projesinin Streamlit sürümü. Sunum, Python kaynak kodu, kamera ile tek kare çekme, fotoğraf analizi ve ışık önizlemesi içerir.

Python 3.12 ile depo kökünde çalıştırın.

```sh
python -m pip install -r web/requirements.txt
python -m streamlit run web/app.py
```

Uygulama giriş dosyası `web/app.py`. YuNet yüz konumunu bulur. HOG, PCA ve RBF SVM yedi yüz ifadesini ayırır. Tahmin, kişinin duygu durumuna ilişkin kesin bir yargı vermez. Fotoğraf sunucuda işlenir. Uygulama fotoğrafı dosyaya kaydetmez. Hazır örnekler, RAF-DB denemelerinde kaydedilmiş tahmin sonuçlarıdır. Veri setinin fotoğrafları dağıtılmaz.

Veri kaynağı: S. Li, W. Deng ve J. Du, *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*, CVPR 2017. [RAF-DB](http://whdeng.cn/RAF/model1.html).

YuNet ağı [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) üzerinden alınmıştır. Lisans metni `src/homtech/ml/YuNet-LICENSE.txt` dosyasındadır.
