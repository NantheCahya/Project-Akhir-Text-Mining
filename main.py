from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse
from datetime import datetime
import argparse, html, json, logging, re, threading, time

import requests
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# ============================================================
# KONFIGURASI
# ============================================================
ROOT = Path(__file__).resolve().parent
DATA, LOGS, MODELS = ROOT / 'data', ROOT / 'logs', ROOT / 'models'
for folder in (DATA, LOGS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

BASE = 'https://www.liputan6.com'
CATS = ['olahraga', 'politik', 'ekonomi', 'kesehatan']
COLS = ['judul', 'tanggal', 'link', 'isi_konten', 'kategori', 'sumber']
TARGET = 100
MAX_WORKERS = 3
MAX_PAGES_PER_TAG = 40
REQUEST_DELAY = 0.7
CONNECT_TIMEOUT, READ_TIMEOUT = 10, 20
MAX_RETRIES = 2

# Halaman tag khusus kategori di Liputan6. Urutan halaman mengikuti urutan situs.
TAG_PAGES = {
    # Beberapa tag dipakai sebagai sumber alternatif. Halaman yang 404
    # langsung dihentikan; program berpindah ke tag berikutnya.
    'olahraga': [
        # Tag lebih spesifik diletakkan di awal agar tambahan artikel dicari lebih dulu.
        f'{BASE}/tag/olahraga-indonesia/text?page={{page}}',
        f'{BASE}/tag/sea-games-2025/text?page={{page}}',
        f'{BASE}/tag/timnas-indonesia/text?page={{page}}',
        f'{BASE}/tag/piala-presiden-2025/text?page={{page}}',
        f'{BASE}/tag/badminton/text?page={{page}}',
        f'{BASE}/tag/bulu-tangkis/text?page={{page}}',
        f'{BASE}/tag/voli/text?page={{page}}',
        f'{BASE}/tag/bola/text?page={{page}}',
        f'{BASE}/tag/olahraga/text?page={{page}}',
        f'{BASE}/tag/sport/text?page={{page}}',
    ],
    'politik': [
        f'{BASE}/tag/politik/text?page={{page}}',
        f'{BASE}/tag/politik-indonesia/text?page={{page}}',
    ],
    'ekonomi': [
        f'{BASE}/tag/ekonomi-indonesia/text?page={{page}}',
        f'{BASE}/tag/ekonomi-nasional/text?page={{page}}',
        f'{BASE}/tag/ekonomi/text?page={{page}}',
    ],
    'kesehatan': [
        f'{BASE}/tag/informasi-kesehatan/text?page={{page}}',
        f'{BASE}/tag/kesehatan/text?page={{page}}',
    ],
}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36',
    'Accept-Language': 'id-ID,id;q=0.9,en-US;q=0.8',
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[logging.FileHandler(LOGS / 'project.log', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger('liputan6_textmining')
thread_local = threading.local()

class BlockedError(RuntimeError):
    pass


class PageNotFoundError(RuntimeError):
    pass


def get(url, session):
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            print(f'[REQUEST] {attempt}/{MAX_RETRIES + 1}: {url}', flush=True)
            response = session.get(url, headers=HEADERS, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
            if response.status_code == 404:
                raise PageNotFoundError(f'HTTP 404: halaman tidak tersedia: {url}')
            if response.status_code in (403, 429):
                raise BlockedError(f'HTTP {response.status_code}; server membatasi permintaan. Hentikan sementara.')
            response.raise_for_status()
            print(f'[OK] HTTP {response.status_code}', flush=True)
            return response.text
        except (BlockedError, PageNotFoundError):
            raise
        except requests.RequestException as exc:
            log.warning('Request gagal (%s/%s) %s: %s', attempt, MAX_RETRIES + 1, url, exc)
            if attempt <= MAX_RETRIES:
                time.sleep(attempt * 2)
    return None


def clean(value):
    value = html.unescape(str(value or ''))
    return re.sub(r'\s+', ' ', BeautifulSoup(value, 'html.parser').get_text(' ', strip=True)).strip()


def walk_json(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from walk_json(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_json(value)


def parse_date(raw):
    if not raw:
        return None
    dt = pd.to_datetime(raw, utc=True, errors='coerce')
    if pd.isna(dt):
        return None
    return dt.tz_convert('Asia/Jakarta')


def parse_article(url, session):
    """Return (article, reason). reason menjelaskan alasan artikel ditolak."""
    page_html = get(url, session)
    if not page_html:
        return None, 'halaman gagal diunduh'

    soup = BeautifulSoup(page_html, 'html.parser')
    title = published = section = body = ''

    for script in soup.find_all('script', type='application/ld+json'):
        try:
            payload = json.loads(script.string or script.get_text())
        except (json.JSONDecodeError, TypeError):
            continue
        for obj in walk_json(payload):
            typ = obj.get('@type', [])
            if isinstance(typ, str):
                typ = [typ]
            if any(t in ('NewsArticle', 'Article', 'ReportageNewsArticle') for t in typ):
                title = title or clean(obj.get('headline') or obj.get('name'))
                published = published or obj.get('datePublished') or obj.get('dateModified') or ''
                section = section or clean(obj.get('articleSection', ''))
                body = body or clean(obj.get('articleBody', ''))

    if not title:
        node = soup.find('meta', property='og:title')
        title = clean(node.get('content')) if node else ''
    if not published:
        for attr, value in [('property', 'article:published_time'), ('name', 'pubdate'), ('name', 'publishdate')]:
            node = soup.find('meta', attrs={attr: value})
            if node and node.get('content'):
                published = node.get('content')
                break
    if not published:
        node = soup.select_one('time[datetime]')
        if node:
            published = node.get('datetime', '')

    # Selector isi artikel dibuat bertingkat agar lebih tahan perubahan layout.
    if len(body) < 500:
        selectors = [
            '[itemprop="articleBody"]',
            'div.article-content-body__item-content',
            'div.read__content',
            'div.article-content',
            'article',
        ]
        best = body
        for selector in selectors:
            node = soup.select_one(selector)
            if not node:
                continue
            clone = BeautifulSoup(str(node), 'html.parser')
            for unwanted in clone.select('script,style,figure,figcaption,button,nav,aside,.baca-juga,.ads,.related-article'):
                unwanted.decompose()
            candidate = clean(clone.get_text(' ', strip=True))
            if len(candidate) > len(best):
                best = candidate
        body = best

    if not title:
        return None, 'judul tidak ditemukan'
    dt = parse_date(published)
    if dt is None:
        return None, f'tanggal publikasi tidak terbaca ({published!r})'
    if dt.year != 2025:
        return None, f'tanggal di luar 2025 ({dt.strftime("%Y-%m-%d")})'
    if len(body) < 500:
        return None, f'isi artikel terlalu pendek ({len(body)} karakter)'

    return {
        'judul': title,
        'tanggal': dt.strftime('%Y-%m-%d %H:%M:%S'),
        'link': url,
        'isi_konten': body,
        'kategori': '',
        'sumber': 'Liputan6.com',
        '_section': section,
    }, None


def extract_article_links(page_html):
    soup = BeautifulSoup(page_html, 'html.parser')
    found = []
    for anchor in soup.select('a[href]'):
        href = anchor.get('href', '').strip()
        if not href:
            continue
        url = urljoin(BASE, href).split('?')[0].rstrip('/')
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if host in ('liputan6.com', 'www.liputan6.com') and '/read/' in parsed.path:
            found.append(url)
    return list(dict.fromkeys(found))


def load_checkpoint():
    path = DATA / 'checkpoint.csv'
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        if not set(COLS).issubset(df.columns):
            raise ValueError(f'Kolom wajib tidak lengkap: {list(df.columns)}')
        df = df[COLS]
        # Hanya deduplikasi URL; tidak mengubah atau menghapus isi checkpoint lama.
        df = df.drop_duplicates(subset=['link'], keep='first')
        return df.to_dict('records')
    except Exception as exc:
        raise RuntimeError(f'Checkpoint tidak dapat dibaca. Jangan hapus/ubah file: {exc}')


def save_checkpoint(rows):
    path = DATA / 'checkpoint.csv'
    temp = DATA / 'checkpoint.tmp.csv'
    pd.DataFrame(rows, columns=COLS).to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)


def progress(counts):
    print('\n========== PROGRES DATASET ==========', flush=True)
    for category in CATS:
        print(f'{category:12}: {counts[category]:3}/{TARGET}', flush=True)
    print(f'TOTAL       : {sum(counts.values())}/400', flush=True)
    print('=====================================\n', flush=True)


def worker(url):
    if not hasattr(thread_local, 'session'):
        thread_local.session = requests.Session()
    try:
        item, reason = parse_article(url, thread_local.session)
        time.sleep(REQUEST_DELAY)
        return url, item, reason, None
    except Exception as exc:
        return url, None, None, exc


def collect():
    print('\n=== SCRAPING LIPUTAN6 2025: TAMBAHAN TAG OLAHRAGA + KATEGORI LAIN ===', flush=True)
    print('[INFO] Tag yang tidak tersedia (404) akan dilewati otomatis; artikel duplikat tidak disimpan.', flush=True)
    rows = load_checkpoint()
    seen = {str(row.get('link', '')).rstrip('/').lower() for row in rows}
    counts = {c: sum(1 for row in rows if row.get('kategori') == c) for c in CATS}
    progress(counts)
    if all(counts[c] >= TARGET for c in CATS):
        print('Target hitungan terpenuhi. Jalankan audit.', flush=True)
        return

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            for category in CATS:
                if counts[category] >= TARGET:
                    print(f'[LEWATI] {category}: target sudah tercapai.', flush=True)
                    continue

                print(f'\n[KATEGORI] {category.upper()} — kekurangan {TARGET-counts[category]} artikel', flush=True)
                category_seen = set()

                # Telusuri setiap tag sampai halaman 404 atau beberapa halaman kosong.
                for template in TAG_PAGES[category]:
                    if counts[category] >= TARGET:
                        break
                    tag_name = template.split('/tag/')[-1].split('/text')[0]
                    print(f'[SUMBER TAG] {tag_name}', flush=True)
                    empty_streak = 0

                    for page_no in range(1, MAX_PAGES_PER_TAG + 1):
                        if counts[category] >= TARGET:
                            break
                        page_url = template.format(page=page_no)
                        print(f'[HALAMAN TAG] {page_url}', flush=True)
                        try:
                            page_html = get(page_url, requests.Session())
                        except PageNotFoundError:
                            print(f'[TAG SELESAI] Halaman {page_no} tidak tersedia (404); pindah ke tag alternatif.', flush=True)
                            break
                        except BlockedError as exc:
                            print(f'[STOP] {exc}', flush=True)
                            save_checkpoint(rows)
                            return

                        if not page_html:
                            empty_streak += 1
                            print(f'[INFO] Halaman gagal dimuat; rangkaian kosong {empty_streak}/3.', flush=True)
                            if empty_streak >= 3:
                                break
                            continue

                        links = extract_article_links(page_html)
                        page_links = []
                        for link in links:
                            key = link.lower().rstrip('/')
                            if key not in seen and key not in category_seen:
                                page_links.append(link)
                                category_seen.add(key)

                        if not page_links:
                            empty_streak += 1
                            print(f'[INFO] Tidak ada URL baru pada halaman {page_no} ({empty_streak}/3).', flush=True)
                            if empty_streak >= 3:
                                print('[INFO] Tiga halaman berturut-turut tanpa URL baru; pindah ke tag alternatif.', flush=True)
                                break
                            continue
                        empty_streak = 0

                        print(f'[INFO] {len(page_links)} URL kandidat; diproses dengan {MAX_WORKERS} worker.', flush=True)
                        futures = {pool.submit(worker, url): url for url in page_links}
                        page_saved = 0
                        for future in as_completed(futures):
                            url = futures[future]
                            try:
                                _, item, reason, error = future.result()
                            except Exception as exc:
                                item, reason, error = None, None, exc

                            key = url.lower().rstrip('/')
                            if error:
                                if isinstance(error, BlockedError):
                                    print(f'[STOP] {error}', flush=True)
                                    save_checkpoint(rows)
                                    return
                                print(f'[GAGAL] {url} | {error}', flush=True)
                                continue
                            if not item:
                                print(f'[TOLAK] {category} | {reason} | {url}', flush=True)
                                continue

                            # Artikel berasal dari halaman tag kategori. Label tetap
                            # perlu ditinjau manual sebelum dataset final.
                            item['kategori'] = category
                            item.pop('_section', None)
                            if counts[category] >= TARGET:
                                continue
                            rows.append({col: item.get(col, '') for col in COLS})
                            seen.add(key)
                            counts[category] += 1
                            page_saved += 1
                            save_checkpoint(rows)
                            print(f'[SIMPAN] {category}: {counts[category]}/{TARGET} | {item["judul"][:95]}', flush=True)

                        print(f'[HALAMAN SELESAI] {page_no}; artikel baru tersimpan: {page_saved}', flush=True)
                        progress(counts)

                if counts[category] < TARGET:
                    print(f'[BELUM CUKUP] {category}: {counts[category]}/{TARGET}. Semua tag yang dikonfigurasi sudah ditelusuri atau tidak tersedia.', flush=True)

    except KeyboardInterrupt:
        print('\n[STOP] Scraping dihentikan. Menyimpan checkpoint...', flush=True)
    finally:
        save_checkpoint(rows)

    pd.DataFrame(rows, columns=COLS).to_csv(DATA / 'kandidat_liputan6_2025.csv', index=False, encoding='utf-8-sig')
    progress(counts)
    print(f'[SELESAI] Kandidat tersimpan: {DATA / "kandidat_liputan6_2025.csv"}', flush=True)
    print('Jalankan: python main.py audit', flush=True)


def audit():
    path = DATA / 'kandidat_liputan6_2025.csv'
    if not path.exists():
        # Jika file kandidat belum ada, gunakan checkpoint.
        path = DATA / 'checkpoint.csv'
    if not path.exists():
        raise FileNotFoundError('Belum ada checkpoint/kandidat. Jalankan collect terlebih dahulu.')
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f'Kolom wajib tidak ditemukan: {sorted(missing)}')
    df = df[COLS].copy()
    df['tanggal_dt'] = pd.to_datetime(df['tanggal'], errors='coerce')
    df['domain_ok'] = df['link'].str.lower().str.match(r'^https?://(www\.)?liputan6\.com/')
    df['tahun_ok'] = df['tanggal_dt'].dt.year.eq(2025)
    df['isi_ok'] = df['isi_konten'].str.len().ge(500)
    df['judul_ok'] = df['judul'].str.strip().ne('')
    df['kategori_ok'] = df['kategori'].isin(CATS)
    df['duplikat_url'] = df['link'].str.lower().str.rstrip('/').duplicated(keep=False)
    df['duplikat_judul'] = df['judul'].str.lower().str.strip().duplicated(keep=False)
    checks = ['domain_ok', 'tahun_ok', 'isi_ok', 'judul_ok', 'kategori_ok']
    df['lolos_teknis'] = df[checks].all(axis=1) & ~df['duplikat_url'] & ~df['duplikat_judul']
    df['catatan'] = df.apply(lambda r: '; '.join([c for c in checks if not r[c]] + (['duplikat_url'] if r['duplikat_url'] else []) + (['duplikat_judul'] if r['duplikat_judul'] else [])), axis=1)
    df.to_csv(LOGS / 'audit_detail.csv', index=False, encoding='utf-8-sig')
    recap = df.groupby('kategori').agg(jumlah=('judul', 'size'), lolos_teknis=('lolos_teknis', 'sum')).reindex(CATS, fill_value=0).reset_index()
    recap['target'] = TARGET
    recap['status'] = recap.apply(lambda r: 'CUKUP TEKNIS - WAJIB REVIEW LABEL' if r.jumlah >= TARGET and r.lolos_teknis >= TARGET else 'BELUM MEMENUHI TARGET', axis=1)
    recap.to_csv(LOGS / 'audit_rekap.csv', index=False, encoding='utf-8-sig')
    df.loc[~df['lolos_teknis']].to_csv(LOGS / 'perlu_perbaikan.csv', index=False, encoding='utf-8-sig')
    print(recap.to_string(index=False))
    valid = df[df['lolos_teknis']]
    if all((valid['kategori'] == c).sum() >= TARGET for c in CATS):
        final = pd.concat([valid[valid['kategori'] == c].head(TARGET) for c in CATS], ignore_index=True)[COLS]
        final.to_csv(DATA / 'dataset_kandidat_400.csv', index=False, encoding='utf-8-sig')
        print('Dataset kandidat teknis dibuat: data/dataset_kandidat_400.csv')
    else:
        print('Belum dibuat 400 baris: jumlah artikel lolos teknis belum cukup.')
    print('Audit teknis tidak menggantikan pemeriksaan label dan relevansi isi secara manual.')


def train():
    path = DATA / 'dataset_final.csv'
    if not path.exists():
        raise FileNotFoundError('Buat data/dataset_final.csv setelah meninjau dataset_kandidat_400.csv secara manual.')
    df = pd.read_csv(path, encoding='utf-8-sig').dropna(subset=['isi_konten', 'kategori'])
    df['kategori'] = df['kategori'].str.lower().str.strip()
    df = df[df['kategori'].isin(CATS)]
    if df.groupby('kategori').size().min() < 2:
        raise ValueError('Setiap kategori memerlukan minimal dua dokumen.')
    X_train, X_test, y_train, y_test = train_test_split(df['isi_konten'], df['kategori'], test_size=0.2, random_state=42, stratify=df['kategori'])
    model = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
        ('clf', LinearSVC(class_weight='balanced')),
    ])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    print('Akurasi:', round(accuracy_score(y_test, prediction), 4))
    print(classification_report(y_test, prediction, labels=CATS, zero_division=0))
    print('Confusion matrix (urutan', CATS, ')\n', confusion_matrix(y_test, prediction, labels=CATS))
    joblib.dump(model, MODELS / 'model_tfidf_linearsvc.joblib')
    pd.DataFrame({'aktual': y_test.values, 'prediksi': prediction, 'teks': X_test.values}).to_csv(LOGS / 'hasil_prediksi.csv', index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description='Text Mining Liputan6 2025 - category-first scraper')
    parser.add_argument('aksi', choices=['collect', 'audit', 'train', 'all'])
    args = parser.parse_args()
    if args.aksi in ('collect', 'all'):
        collect()
    if args.aksi in ('audit', 'all'):
        audit()
    if args.aksi == 'train':
        train()

if __name__ == '__main__':
    main()
