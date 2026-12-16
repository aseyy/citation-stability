# Batas tiga pembalikan pada pencocokan dua sitasi

Catatan untuk pengembangan makalah. Hasil matematis ini diturunkan untuk model di bawah. Status kebaruan dalam literatur masih perlu ditinjau.

## Model dan klaim

Dua kalimat memiliki vektor satuan $q_1,q_2$. Untuk masing-masing referensi $i$, gunakan vektor judul $t_i$ dan abstrak $a_i$ yang tetap. Asumsikan $t_i+x a_i$ tidak nol di seluruh $0\le x\le 1$. Asumsi ini terpenuhi untuk vektor frekuensi nonnegatif dengan judul tidak nol. Bobot $x$ sama untuk kedua referensi.

$$
d_i(x)=\frac{t_i+x a_i}{\|t_i+x a_i\|},\quad
M(x)=(q_1-q_2)\cdot(d_1(x)-d_2(x)).
$$

Dengan mengembangkan hasil kali titik, $M$ menjadi jumlah dua skor kosinus untuk pasangan asli dikurangi jumlah dua skor untuk pasangan tertukar. Pembalikan terjadi ketika tanda $M$ berubah. Nilai nol yang hanya disentuh, seri di ujung interval, dan seri di seluruh interval tidak dihitung sebagai pembalikan.

**Proposisi.** Di bawah asumsi ini, keputusan dapat berbalik paling banyak tiga kali. Batas ini dapat dicapai.

## Bukti batas atas

Tulis $v=q_1-q_2$, $N_i(x)=v\cdot(t_i+x a_i)$, $Q_i(x)=\|t_i+x a_i\|^2$, dan $f_i=N_i/\sqrt{Q_i}$. Maka $N_i$ berderajat paling tinggi satu, $Q_i$ berderajat paling tinggi dua, dan $M=f_1-f_2$.

Jika $t_i,a_i$ bergantung linier untuk salah satu dokumen, arah ternormalisasinya konstan pada interval yang ditinjau. Menyamakan fungsi satunya dengan konstanta $c$ memberi $N_j^2-c^2 Q_j=0$, yang berderajat paling tinggi dua. Jika polinom ini identik nol, kontinuitas membuat $f_j$ konstan. Dengan demikian kasus ini juga memenuhi batas.

Sekarang kedua pasangan vektor judul dan abstrak bebas linier. Maka $Q_1,Q_2>0$ untuk seluruh garis real. Setiap nol $M$ adalah akar dari

$$
P=N_1^2Q_2-N_2^2Q_1=Q_1Q_2(f_1-f_2)(f_1+f_2).
$$

1. Jika $P$ identik nol, maka $|f_1|=|f_2|$. Di luar nol bersama kedua pembilang, masing-masing fungsi memiliki tanda tetap pada setiap interval. Karena pembilang linier, paling banyak ada satu nol bersama kecuali keduanya identik nol. Maka paling banyak ada satu pembalikan.
2. Jika $P$ tidak nol dan berderajat paling tinggi tiga, batas langsung berlaku.
3. Jika derajat $P$ empat, definisikan $b_i=(v\cdot a_i)/\|a_i\|$. Koefisien pangkat empat ialah $\|a_1\|^2\|a_2\|^2(b_1^2-b_2^2)$, sehingga $b_1+b_2\ne0$. Di $+\infty$ fungsi $f_1+f_2$ menuju $b_1+b_2$ dan di $-\infty$ menuju kebalikannya. Kontinuitas menjamin setidaknya satu akar nyata untuk faktor jumlah. Jika akar ini bukan akar $M$, ia menyisakan paling banyak tiga akar untuk $M$. Jika akar ini juga akar $M$, kedua pembilang bernilai nol di sana, sehingga $P$ mempunyai akar berlipat sedikitnya dua. Dalam kedua situasi $M$ memiliki paling banyak tiga akar berbeda.

Karena setiap pembalikan memerlukan nol tersendiri, jumlah pembalikan paling banyak tiga. Perluasan ke garis real dalam bukti hanya dipakai untuk menghitung akar. Bobot percobaan tetap pada $[0,1]$.

## Contoh yang mencapai batas

Pada [Dynamic Contextualized Word Embeddings](https://aclanthology.org/2021.acl-long.542/), gunakan bagian 3 [ACL Citation Dataset](https://github.com/citation-minami-lab/acl-citation-dataset) dengan indeks referensi 55 dan 4. Dengan tokenisasi dan penghapusan penanda sitasi yang sama seperti skrip awal diperoleh

$$
M(x)=
\frac{(3+22x)/\sqrt{29}-8x/\sqrt{10}}{\sqrt{6+18x+220x^2}}
-
\frac{(2+24x)/\sqrt{29}-7x/\sqrt{10}}{\sqrt{3+8x+300x^2}}.
$$

| Bobot | Margin (pembulatan) | Pasangan terpilih |
|---:|---:|---|
| 0 | +0,013007 | Asli |
| 0,1 | −0,003086 | Tertukar |
| 0,2 | +0,001132 | Asli |
| 1 | −0,013011 | Tertukar |

Empat tanda berselang-seling memberi tiga interval terpisah dengan pembalikan. Bersama batas atas, ini membuktikan bahwa tiga tepat dapat terjadi. Untuk memeriksa tanda tanpa bergantung pada pembulatan floating point, gunakan kode Python berikut dengan $x=i/10$. Setiap akar kuadrat dijepit oleh dua bilangan rasional berjarak $10^{-12}$.

```python
from math import isqrt
from fractions import Fraction as F

def bounds(n):
    scale = 10**12
    k = isqrt(n * scale**2)
    return F(k, scale), F(k+1, scale)

def score(a, b, c):
    p, q = bounds(29*c)
    r, s = bounds(10*c)
    return a/q - b/r, a/p - b/s

for i, expected in [(0, 1), (1, -1), (2, 1), (10, -1)]:
    lo1, hi1 = score(30+22*i, 8*i, 600+180*i+220*i*i)
    lo2, hi2 = score(20+24*i, 7*i, 300+80*i+300*i*i)
    assert (lo1-hi2 > 0) if expected == 1 else (hi1-lo2 < 0)
```

## Cakupan eksperimen

Jalankan `python3 -B batas_pembalikan.py` dari folder ini. Skrip mencari kandidat akar polinom secara numerik, kemudian memeriksa perubahan tanda pada margin asli. Pencarian numerik saja dapat melewatkan akar yang nyaris berimpit. Pemeriksaan eksak terpisah untuk hitungan kata mentah dijelaskan di bawah. Bukti matematis dan contoh di atas tidak bergantung pada pemindaian grid.

Dari 44.923 pasangan dalam 6.932 artikel, ditemukan 37.197 tanpa pembalikan, 7.637 dengan satu, 88 dengan dua, dan satu dengan tiga. Pasangan dari artikel yang sama tidak independen. Frekuensi yang dilaporkan hanya berlaku untuk sampel, tokenisasi, dan representasi ini. Klaim batas tidak berlaku otomatis untuk lebih dari dua kandidat, bobot yang berubah terpisah, atau representasi nonlinier lain.

Pembanding yang mudah diperiksa adalah interpolasi margin $(1-x)M(0)+xM(1)$. Bentuk ini afin sehingga hanya bisa berbalik paling banyak satu kali. Perbandingan tersebut mengisolasi perbedaan antara mencampur skor akhir dan mencampur vektor sebelum normalisasi.

## Pemeriksaan eksak pada semua pasangan frekuensi mentah

Misalkan panjang kuadrat dua kalimat sebelum normalisasi ialah $n_1,n_2$. Setelah mengalikan $P$ dengan $n_1n_2$, setiap koefisien berbentuk $A+B\sqrt{n_1n_2}$ untuk bilangan bulat $A,B$. Jika tandanya berlawanan, bandingkan $A^2$ dengan $B^2n_1n_2$ menggunakan bilangan bulat.

Di setiap interval terbuka $(l/d,(l+1)/d)$, substitusi $w=(l+(l+1)x)/(d(1+x))$ memetakan $x>0$ ke interior interval. Kalikan dengan $d^4(1+x)^4$ yang positif. Menurut [aturan tanda Descartes, Teorema 2](https://doi.org/10.1016/j.jsc.2005.02.004), banyaknya variasi tanda koefisien tak nol membatasi jumlah akar positif dengan multiplisitas. Jika variasi paling banyak satu, cukup bandingkan tanda margin asli tepat di dalam kedua ujung. Jika variasinya dua dan kedua pembilang memiliki nol bersama di interior, akar berlipat ini menghabiskan kedua kemungkinan akar.

Ketika tanda pembilang berbeda, tanda margin mengikuti urutan kedua tanda itu. Ketika keduanya sama dan tidak nol, tanda margin sama dengan tanda polinom dikali tanda pembilang pertama karena faktor jumlah memiliki tanda tersebut. Gunakan koefisien tak nol pertama dan terakhir untuk limit tanda dari dalam interval. Jika satu pembilang identik nol, fungsi lainnya menentukan keputusan. Jika polinom identik nol, kedua fungsi berimpit atau berlawanan dan hanya mungkin berganti tanda di nol bersama.

Untuk kasus lain, bagi dua lalu tambahkan satu jika tanda di kedua sisi titik potong berlawanan. Batas 80 tingkat memicu galat bila belum tuntas. Semua pasangan selesai dan jumlah pembalikannya cocok dengan pencarian numerik. Lokasi akar dilaporkan sebagai pendekatan. Hitungan TF-IDF dan embedding tidak termasuk verifikasi eksak ini.
