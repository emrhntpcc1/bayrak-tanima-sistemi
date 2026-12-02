"""
GPU testi
=========
PyTorch'un ekran kartını (CUDA) görüp görmediğini ve gerçekten
CPU'dan hızlı çalışıp çalışmadığını kontrol eder.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python src\\check_gpu.py
"""

import time

import torch
import torchvision

print(f"PyTorch sürümü      : {torch.__version__}")
print(f"torchvision sürümü  : {torchvision.__version__}")
print(f"CUDA kullanılabilir : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit("GPU bulunamadı. Eğitim CPU'da çok yavaş olur; Colab'ı düşünmeliyiz.")

gpu = torch.device("cuda")
props = torch.cuda.get_device_properties(gpu)
print(f"GPU                 : {props.name}")
print(f"GPU belleği (VRAM)  : {props.total_memory / 1024**3:.1f} GB")


def benchmark(device, n=4096, repeat=10):
    """İki büyük matrisi çarpma süresini ölçer (sinir ağlarının temel işlemi)."""
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    a @ b  # ısınma turu: ilk çağrıdaki kurulum maliyetini ölçüme katmamak için
    if device.type == "cuda":
        torch.cuda.synchronize()  # GPU işleri sıraya koyar; bitmesini bekliyoruz
    start = time.perf_counter()
    for _ in range(repeat):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat


cpu_t = benchmark(torch.device("cpu"))
gpu_t = benchmark(gpu)
print(f"\nMatris çarpımı 4096x4096 -> CPU: {cpu_t*1000:.0f} ms | GPU: {gpu_t*1000:.1f} ms "
      f"| GPU {cpu_t/gpu_t:.0f} kat hızlı")

# Kullanacağımız türden küçük bir CNN ile deneme: 32 görsellik bir grup (batch).
# Burada önceden eğitilmiş ağırlıkları indirmiyoruz (weights=None);
# amaç sadece modelin GPU'da çalıştığını ve belleğe sığdığını görmek.
model = torchvision.models.mobilenet_v3_large(weights=None, num_classes=72).to(gpu)
x = torch.randn(32, 3, 224, 224, device=gpu)   # 32 adet 224x224 RGB görsel
y = torch.randint(0, 72, (32,), device=gpu)    # rastgele etiketler
opt = torch.optim.Adam(model.parameters())

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
for _ in range(20):  # 20 eğitim adımı: ileri geçiş + kayıp + geri yayılım + güncelleme
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
step = (time.perf_counter() - start) / 20
print(f"\nMobileNetV3 eğitim adımı (batch=32): {step*1000:.0f} ms")
print(f"Kullanılan en yüksek GPU belleği    : {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
print(f"Tahmini süre / epoch (3.380 görsel) : ~{3380 / 32 * step:.0f} sn (veri okuma hariç)")
print("\nGPU hazır.")
