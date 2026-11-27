import argparse
import csv
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "https://ocw.uns.ac.id"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

FAKULTAS_ALIASES = {
    "FK": "FAKULTAS KEDOKTERAN",
    "FMIPA": "FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM",
    "FATISDA": "FAKULTAS TEKNOLOGI INFORMASI DAN SAINS DATA",
    "FT": "FAKULTAS TEKNIK",
    "FP": "FAKULTAS PERTANIAN",
    "FEB": "FAKULTAS EKONOMI DAN BISNIS",
    "FH": "FAKULTAS HUKUM",
    "FISIP": "FAKULTAS ILMU SOSIAL DAN POLITIK",
    "FIB": "FAKULTAS ILMU BUDAYA",
    "FSRD": "FAKULTAS SENI RUPA DAN DESAIN",
    "FKIP": "FAKULTAS KEGURUAN DAN ILMU PENDIDIKAN",
    "FKOR": "FAKULTAS KEOLAHRAGAAN",
    "FPSI": "FAKULTAS PSIKOLOGI",
    "FAPET": "FAKULTAS PETERNAKAN",
    "SV": "FAKULTAS SEKOLAH VOKASI",
    "SPS": "FAKULTAS SEKOLAH PASCASARJANA",
}


def fetch_bytes(url_or_path: str, retries: int = 3, timeout: int = 25) -> bytes:
    url = BASE_URL + url_or_path if url_or_path.startswith("/") else url_or_path
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404:
                break
            if attempt < retries:
                time.sleep(1.5 * attempt)
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_html(url_or_path: str, retries: int = 3) -> str:
    return fetch_bytes(url_or_path, retries=retries).decode("utf-8", errors="ignore")


def clean_text(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    return " ".join(text.split()).strip()


def slugify(value: str) -> str:
    value = html.unescape(value).strip()
    value = re.sub(r"[^\w\s-]", "", value)
    value = re.sub(r"[\s_-]+", "_", value)
    return value.strip("_") or "unknown"


def discover_fakultas() -> dict[str, str]:
    """Return mapping of uppercase faculty name -> /site/listjur?id=... path."""
    page = fetch_html("/site/index")
    fakultas_map: dict[str, str] = {}
    for match in re.finditer(
        r'href="(/site/listjur\?id=[^"]+)"[^>]*>(.*?)</a>', page, re.S
    ):
        path = html.unescape(match.group(1))
        label = clean_text(match.group(2))
        label = re.sub(r"\s*Detail\s*$", "", label, flags=re.I).strip().upper()
        if label:
            fakultas_map[label] = path
    return fakultas_map


def parse_prodi_list(listjur_html: str) -> list[dict]:
    """Parse table of Program Studi from /site/listjur page."""
    tbody = re.search(r"<tbody>(.*?)</tbody>", listjur_html, re.S)
    if not tbody:
        return []
    prodi_list = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody.group(1), re.S):
        cols = [
            clean_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        link_m = re.search(r'href="(/site/listmakul\?id=[^"]+)"', row)
        if len(cols) >= 4 and link_m:
            prodi_list.append(
                {
                    "no": cols[0],
                    "prodi": cols[1],
                    "jenjang": cols[2],
                    "akreditasi": cols[3],
                    "url_listmakul": html.unescape(link_m.group(1)),
                }
            )
    return prodi_list


def parse_makul_list(listmakul_html: str) -> list[dict]:
    """Parse table of Mata Kuliah from /site/listmakul page."""
    tbody = re.search(r"<tbody>(.*?)</tbody>", listmakul_html, re.S)
    if not tbody:
        return []
    makul_list = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody.group(1), re.S):
        cols = [
            clean_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        link_m = re.search(r'href="(/site/detailmakul\?params=[^"]+)"', row)
        if len(cols) >= 4 and link_m:
            makul_list.append(
                {
                    "no": cols[0],
                    "nama_mk": cols[1],
                    "sks": cols[2],
                    "semester": cols[3],
                    "url_detailmakul": html.unescape(link_m.group(1)),
                }
            )
    return makul_list


def parse_detail_makul(detail_html: str) -> list[dict]:
    """Parse RPS file entries inside #collapseOne on /site/detailmakul page."""
    collapse1 = re.search(
        r'id="collapseOne".*?<tbody>(.*?)</tbody>', detail_html, re.S
    )
    if not collapse1:
        return []
    rps_rows = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", collapse1.group(1), re.S):
        cols = [
            clean_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        if len(cols) < 6:
            continue
        konten_m = re.search(r'value="(/site/kontensilabus\?id=[^"]+)"', row)
        title_m = re.search(r'title="([^"]+)"', row)
        s3_key = ""
        if title_m:
            key_m = re.search(r"file\s+([^\s\"']+)", title_m.group(1))
            if key_m:
                s3_key = key_m.group(1)
        rps_rows.append(
            {
                "no": cols[0],
                "kode_mk": cols[1],
                "terakhir_diubah": cols[2],
                "kelas": cols[3],
                "tahun": cols[4],
                "tipe_file": cols[5],
                "url_kontensilabus": html.unescape(konten_m.group(1))
                if konten_m
                else "",
                "s3_key": s3_key,
            }
        )
    return rps_rows


def resolve_presigned_pdf_url(kontensilabus_path: str) -> str:
    """Fetch /site/kontensilabus?id=... and extract the pre-signed cdnb.uns.ac.id PDF URL."""
    modal_html = fetch_html(kontensilabus_path)
    match = re.search(r'href="(https://cdnb\.uns\.ac\.id/[^"]+)"', modal_html)
    if not match:
        match = re.search(r'data="(https://cdnb\.uns\.ac\.id/[^"]+)"', modal_html)
    return html.unescape(match.group(1)) if match else ""


def save_manifest(records: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "manifest.jsonl"
    csv_path = out_dir / "manifest.csv"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OCW UNS Raw RPS PDF Downloader (FK & FMIPA)"
    )
    parser.add_argument(
        "--fakultas",
         nargs="+",
        default=["FK", "FMIPA"],
        help="Daftar kode/nama fakultas (default: FK FMIPA). Gunakan ALL untuk semua fakultas.",
    )
    parser.add_argument(
        "--jenjang",
        nargs="*",
        default=None,
        help="Filter jenjang (contoh: S1 D4 Profesi S2 S3 Sp1 Sp2). Kosongkan untuk semua jenjang.",
    )
    parser.add_argument(
        "--prodi",
        type=str,
        default=None,
        help="Filter substring nama prodi (contoh: 'Matematika' atau 'Kedokteran').",
    )
    parser.add_argument(
        "--max-prodi",
        type=int,
        default=None,
        help="Batas jumlah prodi per fakultas (untuk uji sampel).",
    )
    parser.add_argument(
        "--max-courses",
        type=int,
        default=None,
        help="Batas jumlah mata kuliah per prodi (untuk uji sampel).",
    )
    parser.add_argument(
        "--all-versions",
        action="store_true",
        help="Unduh semua versi RPS jika satu MK punya >1 file (default: hanya versi terbaru).",
    )
    parser.add_argument(
        "--list-prodi-only",
        action="store_true",
        help="Hanya tampilkan daftar prodi tanpa mengunduh RPS.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/raw_rps",
        help="Direktori tujuan penyimpanan PDF dan manifest (default: data/raw_rps).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="Jeda antar request dalam detik (default: 0.3).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    print("[1/4] Mengambil direktori Fakultas dari ocw.uns.ac.id ...")
    fakultas_map = discover_fakultas()

    target_fakultas: list[tuple[str, str]] = []
    if len(args.fakultas) == 1 and args.fakultas[0].upper() == "ALL":
        target_fakultas = list(fakultas_map.items())
    else:
        for fk_arg in args.fakultas:
            key = FAKULTAS_ALIASES.get(fk_arg.upper(), fk_arg.upper())
            if key in fakultas_map:
                target_fakultas.append((key, fakultas_map[key]))
            else:
                print(f"  [!] Fakultas '{fk_arg}' tidak ditemukan di OCW.")

    if not target_fakultas:
        print("Tidak ada fakultas yang valid. Selesai.")
        sys.exit(1)

    manifest_records: list[dict] = []
    manifest_jsonl = out_dir / "manifest.jsonl"
    if manifest_jsonl.exists():
        with manifest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    manifest_records.append(json.loads(line))

    existing_by_key = {
        (r.get("fakultas"), r.get("prodi"), r.get("jenjang"), r.get("kode_mk"), r.get("nama_mk")): r
        for r in manifest_records
    }

    completed_course_keys: set[tuple[str, str, str, str]] = set()
    for r in manifest_records:
        st = r.get("status", "")
        lp = r.get("local_pdf_path", "")
        if (st in ("DOWNLOADED", "SKIPPED_EXISTS") and lp and Path(lp).exists()) or st == "NO_RPS_UPLOADED":
            completed_course_keys.add(
                (
                    r.get("fakultas", ""),
                    r.get("prodi", ""),
                    r.get("jenjang", ""),
                    (r.get("nama_mk") or "").strip().lower(),
                )
            )

    jenjang_filter = (
        {j.upper() for j in args.jenjang} if args.jenjang else None
    )

    for fak_name, fak_url in target_fakultas:
        print(f"\n[2/4] Memuat daftar Prodi untuk {fak_name} ...")
        try:
            prodi_list = parse_prodi_list(fetch_html(fak_url))
        except Exception as exc:
            print(f"  [!] Gagal memuat daftar prodi untuk {fak_name}: {exc}")
            continue

        if jenjang_filter:
            prodi_list = [
                p for p in prodi_list if p["jenjang"].upper() in jenjang_filter
            ]
        if args.prodi:
            prodi_list = [
                p
                for p in prodi_list
                if args.prodi.lower() in p["prodi"].lower()
            ]
        if args.max_prodi is not None:
            prodi_list = prodi_list[: args.max_prodi]

        print(f"  -> Ditemukan {len(prodi_list)} prodi sesuai filter.")
        for p in prodi_list:
            print(f"     - [{p['jenjang']}] {p['prodi']} (Akreditasi: {p['akreditasi']})")

        if args.list_prodi_only:
            continue

        for p_idx, prodi in enumerate(prodi_list, start=1):
            prodi_label = f"{prodi['jenjang']}_{prodi['prodi']}"
            print(
                f"\n[3/4] ({p_idx}/{len(prodi_list)}) Mengambil daftar MK: [{prodi['jenjang']}] {prodi['prodi']} ..."
            )
            try:
                makul_list = parse_makul_list(fetch_html(prodi["url_listmakul"]))
            except Exception as exc:
                print(
                    f"  [!] Halaman daftar MK tidak dapat diakses ({exc}) -> Melewati prodi ini."
                )
                continue

            total_found = len(makul_list)
            if args.max_courses is not None:
                makul_list = makul_list[: args.max_courses]
            print(
                f"  -> Diproses {len(makul_list)} dari {total_found} mata kuliah."
            )

            for m_idx, mk in enumerate(makul_list, start=1):
                course_check_key = (
                    fak_name,
                    prodi["prodi"],
                    prodi["jenjang"],
                    mk["nama_mk"].strip().lower(),
                )
                if not args.all_versions and course_check_key in completed_course_keys:
                    print(
                        f"  [{m_idx}/{len(makul_list)}] {mk['nama_mk']} -> Sudah tercatat di manifest (Skip cepat)"
                    )
                    continue

                time.sleep(args.delay)
                try:
                    detail_html = fetch_html(mk["url_detailmakul"])
                    rps_rows = parse_detail_makul(detail_html)
                except Exception as exc:
                    print(f"  [!] Gagal memuat detail MK {mk['nama_mk']}: {exc}")
                    continue

                if not rps_rows:
                    rec = {
                        "fakultas": fak_name,
                        "prodi": prodi["prodi"],
                        "jenjang": prodi["jenjang"],
                        "kode_mk": "",
                        "nama_mk": mk["nama_mk"],
                        "sks": mk["sks"],
                        "semester": mk["semester"],
                        "tahun_rps": "",
                        "terakhir_diubah": "",
                        "s3_key": "",
                        "url_detail_mk": BASE_URL + mk["url_detailmakul"],
                        "local_pdf_path": "",
                        "status": "NO_RPS_UPLOADED",
                    }
                    existing_by_key[
                        (fak_name, prodi["prodi"], prodi["jenjang"], "", mk["nama_mk"])
                    ] = rec
                    print(
                        f"  [{m_idx}/{len(makul_list)}] {mk['nama_mk']} -> Belum ada file RPS"
                    )
                    continue

                # Sort descending by terakhir_diubah / tahun so index 0 is newest
                rps_rows.sort(
                    key=lambda r: (r.get("tahun", ""), r.get("terakhir_diubah", "")),
                    reverse=True,
                )
                selected_rows = rps_rows if args.all_versions else [rps_rows[0]]

                for rps in selected_rows:
                    kode_mk = rps["kode_mk"] or "NOKODE"
                    fname = f"{slugify(kode_mk)}_{slugify(mk['nama_mk'])}_{slugify(rps['tahun'] or 'NA')}.pdf"
                    pdf_dir = (
                        out_dir
                        / slugify(fak_name)
                        / slugify(prodi_label)
                    )
                    pdf_path = pdf_dir / fname

                    status = "DOWNLOADED"
                    if pdf_path.exists() and pdf_path.stat().st_size > 100:
                        status = "SKIPPED_EXISTS"
                        print(
                            f"  [{m_idx}/{len(makul_list)}] {kode_mk} - {mk['nama_mk']} -> Sudah ada ({pdf_path.name})"
                        )
                    else:
                        try:
                            presigned_url = resolve_presigned_pdf_url(
                                rps["url_kontensilabus"]
                            )
                            if not presigned_url:
                                status = "NO_PRESIGNED_URL"
                            else:
                                pdf_bytes = fetch_bytes(presigned_url)
                                if not pdf_bytes.startswith(b"%PDF"):
                                    status = "INVALID_PDF_CONTENT"
                                else:
                                    pdf_dir.mkdir(parents=True, exist_ok=True)
                                    pdf_path.write_bytes(pdf_bytes)
                                    print(
                                        f"  [{m_idx}/{len(makul_list)}] {kode_mk} - {mk['nama_mk']} -> Tersimpan ({len(pdf_bytes)//1024} KB)"
                                    )
                        except Exception as exc:
                            status = f"ERROR: {exc}"
                            print(
                                f"  [!] Gagal unduh PDF {kode_mk} {mk['nama_mk']}: {exc}"
                            )

                    rec = {
                        "fakultas": fak_name,
                        "prodi": prodi["prodi"],
                        "jenjang": prodi["jenjang"],
                        "kode_mk": rps["kode_mk"],
                        "nama_mk": mk["nama_mk"],
                        "sks": mk["sks"],
                        "semester": mk["semester"],
                        "tahun_rps": rps["tahun"],
                        "terakhir_diubah": rps["terakhir_diubah"],
                        "s3_key": rps["s3_key"],
                        "url_detail_mk": BASE_URL + mk["url_detailmakul"],
                        "local_pdf_path": str(pdf_path.as_posix())
                        if status in ("DOWNLOADED", "SKIPPED_EXISTS")
                        else "",
                        "status": status,
                    }
                    existing_by_key[
                        (
                            fak_name,
                            prodi["prodi"],
                            prodi["jenjang"],
                            rps["kode_mk"],
                            mk["nama_mk"],
                        )
                    ] = rec

            save_manifest(list(existing_by_key.values()), out_dir)

    if not args.list_prodi_only:
        all_recs = list(existing_by_key.values())
        save_manifest(all_recs, out_dir)
        ok_count = sum(
            1 for r in all_recs if r["status"] in ("DOWNLOADED", "SKIPPED_EXISTS")
        )
        print(
            f"\n[4/4] Selesai! Total record manifest: {len(all_recs)} (PDF tersedia: {ok_count})."
        )
        print(f"      Manifest disimpan di: {out_dir / 'manifest.csv'} & {out_dir / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
