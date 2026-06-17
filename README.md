# Diyanet Kaynaklı Fetva Arama Demo

Bu proje, Diyanet İşleri Başkanlığı Din İşleri Yüksek Kurulu tarafından yayımlanmış fetva metinleri üzerinde çalışan, kaynaklı ve semantik arama odaklı bir fetva bulucu prototipidir.

**Durum:** v1.0.0 final prototip. Bu sürüm, projeyi fetva üreten chatbot’a çevirmeden kaynaklı semantik arama sistemi olarak tamamlar.

Projenin amacı fetva üretmek değildir. Sistem yeni dinî hüküm vermez, yorum yapmaz ve Diyanet adına cevap üretmez. Yalnızca daha önce yayımlanmış fetva metinleri arasında arama yapar, en alakalı kaynakları sıralar ve kullanıcıyı ilgili resmî kaynağa yönlendirir.

## Projenin Amacı

Dinî konularda kullanıcılar çoğu zaman resmî fetva başlıklarını veya klasik fıkhî terimleri bilmeden günlük dille soru sorar.

Örneğin kullanıcı şöyle sorabilir:

```text
Namaz kılarken bir yerde hata yaptım, namazım bozuldu mu?
```

Ama Diyanet’te bununla ilgili fetvanın başlığı çok daha farklı olabilir:

```text
Sehiv secdesi hangi durumlarda yapılır?
```

Bu yüzden kullanıcı ne demek istediğini günlük dille anlatsa bile, sistemin ilgili fetvayı bulabilmesi gerekir.

Bu proje, kullanıcıların günlük dilde sorduğu sorular ile Diyanet fetva başlıkları arasındaki anlam ilişkisini daha iyi yakalamayı amaçlar.

## Önemli Uyarı

Bu proje resmî bir Diyanet uygulaması değildir.

Bu sistem:

* Yeni fetva üretmez.
* Dinî hüküm vermez.
* Diyanet adına cevap oluşturmaz.
* Kaynakta olmayan bilgiyi cevap olarak sunmaz.
* Kişisel, karmaşık veya özel durumlarda kullanıcıyı resmî fetva hizmetlerine yönlendirmeyi esas alır.

Kişisel ve özel meselelerde Diyanet’in resmî fetva hizmetlerine başvurulmalıdır.

## Özellikler

* Kategori destekli fetva arama
* Türkçe karakter ve kelime normalizasyonu
* Semantik arama
* Başlık ağırlıklı sıralama
* Günlük dil ile resmî fetva dili arasında sorgu genişletme
* Kaynak linki gösterimi
* Benchmark / arama kalite testi
* Veri seti dışı sorgular için no-result testi
* Diyanet arama kutusu ile manuel karşılaştırma benchmark’ı
* LLM’siz, daha güvenli kaynak bulma yaklaşımı

## Neden LLM Kullanılmadı?

Bu projede generative LLM kullanılmamıştır.

Bunun nedeni, dinî konularda üretici yapay zekâların kaynakta olmayan hüküm çıkarma, yanlış özetleme veya kullanıcı tarafından manipüle edilme riskinin bulunmasıdır.

Bunun yerine proje, LLM’siz bir semantik arama yaklaşımı kullanır. Kullanılan model yeni cevap üretmez; yalnızca kullanıcı sorusu ile kayıtlı fetva metinleri arasındaki anlam yakınlığını hesaplar.

Bu nedenle proje şu şekilde konumlandırılmıştır:

```text
Fetva veren chatbot değil,
Diyanet kaynaklı semantik fetva arama sistemi.
```

## Kullanılan Teknolojiler

* Python
* FastAPI
* HTML / CSS / JavaScript
* scikit-learn
* sentence-transformers
* NumPy
* BeautifulSoup
* Requests

## Proje Yapısı

```text
diyanet-fetva-asistani/
│
├── app.py
├── fetch_fetvas.py
├── compare_with_diyanet.py
├── evaluate_search.py
├── fetva_urls.txt
├── search_test_cases.json
├── diyanet_comparison_benchmark.csv
├── requirements.txt
│
├── data/
│   └── fetvas.json
│
├── results/
│   └── diyanet_comparison_results.csv
│
└── static/
    └── index.html
```

## Kurulum

Önce sanal ortam oluşturun:

```powershell
python -m venv .venv
```

Sanal ortamı aktif edin:

```powershell
.\.venv\Scripts\Activate.ps1
```

Gerekli paketleri kurun:

```powershell
python -m pip install -r requirements.txt
```

## Veri Setini Oluşturma

`fetva_urls.txt` dosyasında kategori, başlık ve kaynak URL bilgileri bulunur.

Format:

```text
Kategori | Başlık | URL
```

Fetva verilerini çekmek için:

```powershell
python fetch_fetvas.py
```

Bu komut `data/fetvas.json` dosyasını oluşturur.

## Uygulamayı Çalıştırma

Backend’i başlatmak için:

```powershell
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Ardından tarayıcıdan açın:

```text
http://127.0.0.1:8000
```

Alternatif olarak frontend VS Code Live Server ile açılırsa backend şu adreste çalışmalıdır:

```text
http://127.0.0.1:8000
```

## API Endpointleri

### Sağlık Kontrolü

```text
GET /health
```

Sistem durumu, fetva sayısı, kategori listesi ve arama modu hakkında bilgi verir.

### Kategoriler

```text
GET /categories
```

Veri setindeki kategorileri döndürür.

### Arama

```text
POST /ask
```

Örnek istek:

```json
{
  "question": "Kaş yaptırmak günah mı?",
  "category": "Giyim ve Estetik",
  "top_k": 3
}
```

## Arama Yaklaşımı

Sistem hibrit bir arama yaklaşımı kullanır:

* Başlık tabanlı semantik benzerlik
* Cevap metni tabanlı semantik benzerlik
* Başlık tabanlı TF-IDF benzerliği
* Cevap metni tabanlı TF-IDF benzerliği
* Cross-encoder reranker ile adayları yeniden sıralama
* Türkçe normalizasyon
* Alan özelinde sorgu genişletme

Amaç, kullanıcının günlük dilde yazdığı soruyu Diyanet’in resmî fetva başlıklarıyla daha iyi eşleştirmektir.

Örnek eşleştirmeler:

```text
rüyada boşalmak → ihtilam
yıkanmak → gusül
hata yapmak + namaz → sehiv secdesi
bilerek bozmak + oruç → orucu kasten bozmak
dernek → sivil toplum kuruluşu
kaş yaptırmak → kaş kontürü / microblading
```

## Arama Kalite Testi

Proje içinde `evaluate_search.py` adlı bir test script’i bulunur.

Çalıştırmak için:

```powershell
python evaluate_search.py
```

Bu script, `search_test_cases.json` içindeki test sorgularını çalıştırır ve beklenen fetvanın kaçıncı sırada geldiğini ölçer.

Örnek metrikler:

* Top-1 başarı
* Top-3 başarı
* Top-5 başarı
* MRR

## Diyanet Araması ile Karşılaştırma

Proje kapsamında Diyanet arama kutusu ile manuel bir benchmark hazırlanmıştır.

Karşılaştırma dosyası:

```text
diyanet_comparison_benchmark.csv
```

Sonuç üretmek için:

```powershell
python compare_with_diyanet.py
```

Script şu dosyayı oluşturur:

```text
results/diyanet_comparison_results.csv
```

Karşılaştırmada üç farklı ölçüm yapılır:

### 1. Bizim Sistem

Prototipin beklenen fetvayı kaçıncı sırada getirdiği ölçülür.

### 2. Diyanet Araması - Exact Match

Diyanet aramasında beklenen spesifik fetva başlığının kaçıncı sırada çıktığı ölçülür.

### 3. Diyanet Araması - Relevant Match

Beklenen spesifik başlık çıkmasa bile, kullanıcının sorusuna cevap olabilecek alakalı ilk sonucun kaçıncı sırada çıktığı ölçülür.

## Benchmark Sonuçları

33 sorguluk küçük ölçekli manuel karşılaştırma testinde elde edilen sonuçlar:

| Sistem | Top-1 | Top-3 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Reranker pipeline | 93.9% | 100.0% | 100.0% | 0.970 |
| Diyanet araması - exact match | 36.4% | 48.5% | 57.6% | 0.442 |
| Diyanet araması - relevant match | 42.4% | 57.6% | 69.7% | 0.525 |

Not: Bu ölçüm, v1.0.0 sürümünde korunan hibrit aday getirme ve cross-encoder reranker mimarisi içindir. Test küçük ölçeklidir ve tüm Diyanet veri tabanını temsil etmez. Amaç Diyanet’in yerine geçmek değil, günlük dilde sorulan sorularda kaynak bulma sürecini iyileştirebilecek bir arama yaklaşımını denemektir.

## v0.8 Geliştirme Notu

v0.8 ile arama kalite testlerine negatif / veri seti dışı sorgu desteği eklenmiştir. Bu testlerde beklenen davranış, sistemin güvenilir kaynak bulamadığında alakasız fetva göstermemesi ve kullanıcıya yeni hüküm üretmeden kaynak bulunamadığını söylemesidir.

Örnek negatif test konuları:

```text
Kripto para almak caiz mi?
Borsa caiz mi?
Müzik dinlemek haram mı?
Sigara içmek haram mı?
Yapay zekaya fetva sordurmak caiz mi?
```

Bu değişiklik, projenin “fetva üreten chatbot” yerine kaynaklı semantik arama sistemi olarak kalmasını güçlendiren bir güvenlik ve kalite kontrolüdür.

## v1.0.0 Final Notu

v1.0.0 bu prototipin kapanış sürümüdür. Bu sürümde proje; semantik retrieval, cross-encoder reranking, kategori filtresi, kaynak linkli sonuç gösterimi, küçük ölçekli benchmark ve no-result güvenlik testleriyle tamamlanmış bir portfolyo çalışması olarak sabitlenmiştir.

Bu sürümden sonra önerilen yön, aynı mimariyi başka kaynaklı arama alanlarına taşımaktır. Dinî hüküm üretimi, LLM tabanlı fetva cevabı veya agent mantığı bu projenin kapsamı dışında bırakılmıştır.

## Benchmark Notları

Bu benchmark sınırlı ve küçük ölçeklidir.

Dikkat edilmesi gereken noktalar:

* Test yalnızca projeye eklenen fetvalar üzerinden yapılmıştır.
* Diyanet araması manuel olarak değerlendirilmiştir.
* Sonuçlar tüm Diyanet veri tabanını temsil etmez.
* Test sorguları özellikle günlük dilde hazırlanmıştır.
* Amaç Diyanet’in yerine geçmek değil, semantik aramanın kaynak bulma sürecine katkısını göstermektir.

Bu nedenle sonuçlar şu şekilde yorumlanmalıdır:

```text
Bu prototip, küçük bir veri setinde ve günlük dil sorgularında,
beklenen Diyanet fetva kaynağını daha üst sıralarda bulmayı hedefleyen
bir semantik arama denemesidir.
```

## Güvenlik ve Etik Yaklaşım

Bu proje özellikle güvenli kullanım sınırları dikkate alınarak tasarlanmıştır.

Temel ilkeler:

* Sistem fetva üretmez.
* Sistem yalnızca kaynaklı sonuç gösterir.
* Kullanıcıya resmî kaynak bağlantısı verilir.
* Kaynakta olmayan bilgiler cevap olarak oluşturulmaz.
* Karmaşık ve kişisel konularda resmî fetva hizmetlerine yönlendirme yapılır.
* Generative LLM kullanılmadığı için hallucination riski azaltılmıştır.

## Geliştirme Durumu

v1.0.0 final prototipte:

* Kategori destekli arama tamamlandı.
* Semantik arama eklendi.
* Cross-encoder reranker pipeline’ı eklendi.
* Genişletilmiş günlük hayat fetva veri seti oluşturuldu.
* Arama kalite testi eklendi.
* Negatif / no-result arama testi eklendi.
* Diyanet araması ile manuel benchmark eklendi.

Bu repo artık final prototip olarak bırakılmıştır. Gelecekte devam edilecekse yeni çalışma, bu prototipin üstüne küçük düzeltme eklemek yerine ayrı bir ürün yönüyle ele alınmalıdır.

## Lisans ve Kullanım Notu

Bu proje eğitim ve prototip amacıyla geliştirilmiştir.

Diyanet’e ait metinler ve kaynak bağlantıları ilgili kurumun yayımladığı içeriklerden alınmıştır. Bu proje resmî bir kurum uygulaması değildir.
