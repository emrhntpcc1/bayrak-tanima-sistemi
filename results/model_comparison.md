| Model | Doğruluk | Macro F1 | Top-5 doğruluk | Hata (test) | Parametre (M) | ONNX boyutu (MB) | CPU süresi (ms/görsel) | GPU süresi (ms/görsel) | Eğitim süresi (dk) | En iyi epoch | Durum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| densenet121 | %99.13 | 0.992 | %99.71 | 6 | 7.03 | 28.0 | 27.3 | 12.7 | 18.4 | 29 | tamam |
| efficientnet_b0 | %98.99 | 0.990 | %99.71 | 7 | 4.10 | 16.2 | 9.5 | 8.2 | 15.6 | 28 | tamam |
| mobilenet_v3 | %98.41 | 0.983 | %99.86 | 11 | 4.29 | 16.7 | 6.3 | 6.0 | 6.9 | 30 | tamam |
| hog_svm | %71.78 | 0.719 | %83.07 | 195 | — | — | 14.0 | — | 10.7 | — | tamam (klasik yöntem, ONNX yok) |

Tüm yöntemler aynı eğitim/doğrulama/test bölümünü (seed=42) kullanır. CNN'ler aynı ön işleme/veri artırma ayarlarıyla eğitilmiştir; hog_svm klasik temel yöntemdir (HOG + HSV renk histogramı + RBF SVM, veri artırma yok). Test kümesi her yöntem için yalnızca bir kez, eğitim bittikten sonra kullanılmıştır. CPU süresi CNN'lerde ONNX Runtime ile, hog_svm'de öznitelik çıkarımı dahil scikit-learn ile ölçülmüştür.

Batch boyutu: 32 (mobilenet_v3); 16 (densenet121, efficientnet_b0). Küçük batch, model 4 GB GPU belleğine sığmadığı için kullanılmıştır; diğer tüm hiperparametreler aynıdır.
