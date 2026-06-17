# Diyanet Fetva Asistanı Demo

Bu proje, Diyanet İşleri Başkanlığı Din İşleri Yüksek Kurulu tarafından yayımlanmış fetva sayfaları üzerinde çalışan basit bir kaynaklı arama demosudur.

Projenin amacı fetva üretmek değildir. Sistem yalnızca daha önce yayımlanmış kaynaklar arasında arama yapar ve ilgili bağlantıları kullanıcıya gösterir.

## Özellikler

- Günlük hayatta sık sorulan fetvalar için kaynaklı arama
- FastAPI tabanlı backend
- Basit HTML/CSS/JavaScript arayüz
- TF-IDF ile benzerlik tabanlı arama
- Kaynak bağlantısı gösterimi
- Basit prompt injection uyarısı

## Kurulum

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Veri Setini Oluşturma
python fetch_fetvas.py

Bu komut fetva_urls.txt dosyasındaki kaynakları okuyarak data/fetvas.json dosyasını oluşturur.

Çalıştırma

Backend'i başlatmak için:

uvicorn app:app --reload --host 127.0.0.1 --port 8000

Ardından arayüzü açmak için:

http://127.0.0.1:8000

Live Server ile kullanılıyorsa frontend http://127.0.0.1:5500 üzerinden, backend ise http://127.0.0.1:8000 üzerinden çalışır.

Önemli Not

Bu proje resmî bir Diyanet uygulaması değildir. Dinî hüküm üretmez, yeni fetva vermez ve kişisel durumlar için bağlayıcı cevap sunmaz.

Kişisel, karmaşık veya özel durum içeren meselelerde Diyanet’in resmî fetva hizmetlerine başvurulmalıdır.

Proje Durumu

Bu repo eğitim ve prototip amaçlı geliştirilmiştir.

Planlanan geliştirmeler:

Kategori desteği
Daha geniş fetva veri seti
Daha iyi Türkçe arama
Kaynaklı özetleme
Prompt injection testleri

Sonra commit ve push:

```powershell
git add README.md
git commit -m "Add README"
git push