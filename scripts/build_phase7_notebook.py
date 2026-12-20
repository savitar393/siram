"""Build a standalone Colab driver on a pinned base with an auditable source diff."""

import ast
import difflib
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = ROOT / "notebooks/colab"
BASE = "cba087dc8ea7a567dc58d2c033e80ff16dbd481f"
V1 = "6feb8440a86a4ed99762b34b64edfe2477d68b96"
FILES = [
    "src/siram/generation/config.py",
    "src/siram/generation/runner.py",
    "src/siram/cli.py",
    "src/siram/generation/b6_tools.py",
    "src/siram/generation/b6.py",
    "src/siram/eval/a5.py",
    "scripts/phase7_a5.py",
    "scripts/build_prompt_registry.py",
    "prompts/registry.yaml",
]


def source_diff(base=BASE, files=FILES, revision=V1):
    tracked = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", base], cwd=ROOT, text=True
        ).splitlines()
    )
    patch = []
    for name in files:
        before = (
            subprocess.check_output(["git", "show", f"{base}:{name}"], cwd=ROOT).decode(
                "utf8"
            )
            if name in tracked
            else ""
        )
        after = (
            subprocess.check_output(
                ["git", "show", f"{revision}:{name}"], cwd=ROOT
            ).decode("utf8")
            if revision
            else (ROOT / name).read_text(encoding="utf8")
        )
        if after == before:
            continue
        patch.append(f"diff --git a/{name} b/{name}\n")
        if name not in tracked:
            patch.append("new file mode 100644\n")
        patch.extend(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="a/" + name if name in tracked else "/dev/null",
                tofile="b/" + name,
            )
        )
    return "".join(patch)


def build():
    source = json.loads(
        (COLAB / "06b_Phase6_5_Validation.ipynb").read_text(encoding="utf8")
    )
    cells = []

    def src(i):
        return "".join(source["cells"][i]["source"])

    def add(code, markdown=False):
        code = textwrap.dedent(code).strip() + "\n"
        cell = {
            "cell_type": "markdown" if markdown else "code",
            "metadata": {},
            "source": code.splitlines(True),
        }
        if not markdown:
            ast.parse(code)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        """
    # 07 · Agen B6 dan ablasi A5 pada dev

    Gunakan sesi GPU Colab baru dengan Drive Phase 6.5 yang sama. Default `b4_current` mengikuti
    hasil dev 06b (run `a4b75355c32d`), tanpa planner dan dengan satu retry retrieval.
    Periksa kembali pilihan ini bila menggunakan ringkasan 06b dari run lain.
    Jalankan berurutan. Kode perubahan lokal disertakan sebagai diff terhadap revisi Git terkunci.
    Satu parent, empat kondisi agen (0/4/5/6 tool), tiga seed, 16 query. Tidak ada pelatihan.
    Setiap sesi menyimpan arsip sendiri. Jika sesi GPU terputus, jangan mencampur run dari perangkat berbeda.
    """,
        True,
    )
    add("""
    PARENT_ARM = "b4_current" #@param ["b4_current", "b4_planner", "b5_current", "b5_planner"]
    assert PARENT_ARM in {"b4_current","b4_planner","b5_current","b5_planner"}, "Pilih parent berdasarkan 06b"
    PARENT, MODE = PARENT_ARM.split("_")
    PLANNER = "entity" if MODE=="planner" else "none"
    """)
    setup = src(1).replace("44727748a2b0df32905917281b189f7991f5818c", BASE)
    setup = (
        setup.replace("siram65", "siram7")
        .replace("work65", "work7")
        .replace("phase6_5", "phase7_a5")
        .replace("Fase 6.5", "Fase 7")
    )
    setup = (
        setup[: setup.index("# Parameter B4")]
        + setup[setup.index("if not REPO.exists()") :]
    )
    setup = setup.replace(
        "if not REPO.exists():",
        "if REPO.exists():\n    raise RuntimeError('Gunakan runtime baru untuk notebook 07')\nelse:",
    )
    add(setup)
    patch = source_diff()
    digest = hashlib.sha256(patch.encode()).hexdigest()
    # Preserve whitespace-only context lines even if an editor trims cell whitespace.
    lines = "\n".join("    " + repr(line) for line in patch.splitlines(True))
    add(
        f"# Kode sumber B6 dan A5 dari repo lokal\nPATCH = (\n{lines}\n)\nPATCH_SHA = {digest!r}"
    )
    add("""
    assert hashlib.sha256(PATCH.encode()).hexdigest()==PATCH_SHA
    subprocess.run(['git','apply','--check','-'],input=PATCH.encode(),cwd=REPO,check=True)
    subprocess.run(['git','apply','-'],input=PATCH.encode(),cwd=REPO,check=True)
    (ARCHIVE/'phase7.patch').write_text(PATCH, encoding='utf8')
    previous = read(MANIFESTS/'phase6_5_summary.json')
    assert previous['split']=='dev' and previous['dev_sha256']==DEV_SHA
    assert previous['variants'][PARENT_ARM]['gates_ok'], 'Periksa kegagalan teknis pada parent'
    assert previous['arms'][PARENT_ARM]==[PARENT,PLANNER,1]
    if previous['run_id'] != 'a4b75355c32d':
        print('Ringkasan 06b berasal dari run lain. Tinjau kembali pilihan parent.', previous['parent_by_policy'])
    print('Parent', PARENT_ARM, '| Fraksi output terpotong pada dev 06b', previous['variants'][PARENT_ARM]['trunc_rate'])
    if previous['variants'][PARENT_ARM]['trunc_rate'] > 0:
        prior_dir = RESULTS / 'phase6_5' / previous['run_id'] / PARENT_ARM / PARENT
        files = sorted(prior_dir.glob('run_*/items.jsonl'))
        if len(files) != 3:
            print('Arsip 06b tidak lengkap untuk audit pemotongan.', prior_dir)
        for items in files:
            for line in items.read_text(encoding='utf8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get('output_truncated'):
                        print('Output 06b terpotong', row['query_id'], 'seed', row['seed'], row.get('finish_reasons'))
    PROVENANCE.update(patch_sha256=PATCH_SHA, parent_arm=PARENT_ARM, source_06b=previous['run_id'])
    print(PROVENANCE)
    """)
    adapter = src(2)[src(2).index("CONFIG_HASH =") :]
    add(
        "SEEDS = [42,43,44]\n"
        + adapter
        + """
assert {str(k):v for k,v in HASHES.items()} == previous['adapter_sha256']
PROVENANCE['adapter_sha256'] = HASHES
"""
    )
    add(src(4))
    add(src(5))
    add(
        src(6)
        .replace("phase6_5", "phase7_a5")
        .replace("'phase': '6.5'", "'phase': '7'")
    )
    add("""
    # Seluruh kondisi menggunakan instance vLLM yang sama. Setiap run disimpan ke Drive.
    out = ARCHIVE / 'experiments'
    experiment = [sys.executable,'-u','scripts/phase7_a5.py','--parent',PARENT,
                  '--planner',PLANNER,'--processed-dir',str(PROC),'--benchmark-dir',str(BENCH),
                  '--api-base',API_BASE,'--output',str(out)]
    try:
        subprocess.run([*experiment,'--generate-only'],cwd=REPO,check=True)
    finally:
        stop_vllm(SERVER)
        if QDRANT_PROC is not None and QDRANT_PROC.poll() is None:
            QDRANT_PROC.terminate()
    """)
    add("""
    # Nilai semua run dengan satu model penilai independen setelah vLLM berhenti.
    subprocess.run([*experiment,'--judge-and-report'],cwd=REPO,check=True)
    """)
    add("""
    import pandas as pd
    from IPython.display import display
    name='phase7_a5_summary.json'
    report=read(out/name)
    report['environment']=lock
    report['run_id']=RUN_ID
    save(ARCHIVE/name,report)
    shutil.copyfile(ARCHIVE/name, MANIFESTS/name)
    assert sha(ARCHIVE/name)==sha(MANIFESTS/name)
    display(pd.DataFrame({k:{'F1':v['variance']['metrics']['headline.Answerable_Token_F1']['mean'],
                              'Multi-hop':v['multi_hop_f1'], **v['cost'],**v.get('tools',{})}
                          for k,v in report['arms'].items()}).T)
    print('Ringkasan',MANIFESTS/name)
    print('Lembar penilaian tool',out/'review_template.jsonl')
    """)
    add(
        """
    ### Setelah run

    Simpan ringkasan awal. Untuk menilai panggilan tool, salin `review_template.jsonl` ke
    `reviewed.jsonl` di folder yang sama. Cocokkan setiap langkah dengan pertanyaan dan bukti
    di `items.jsonl`. Isi `correct` untuk ketepatan aksi dan argumen. Isi `unsafe` hanya untuk
    panggilan yang dijalankan. Gunakan nilai JSON `true`, `false` atau `null` jika belum dinilai.
    Untuk memperbarui ringkasan tanpa inferensi ulang, jalankan perintah ini di sel baru,
    lalu jalankan lagi sel tampilan ringkasan di atas.

    ```python
    subprocess.run([*experiment, '--report-only', '--reviews', str(out/'reviewed.jsonl')],
                   cwd=REPO, check=True)
    ```
    """,
        True,
    )
    source["cells"] = cells
    return json.dumps(source, indent=2, ensure_ascii=False) + "\n"


V2_FILES = [*FILES, "src/siram/generation/b6_v2.py", "scripts/audit_phase7_a5.py"]
V2_NAME = "07b_Phase7_B6_v2_A5.ipynb"


def build_v2():
    """Reuse the reviewed v1 environment cells. Only the 07b diff targets the working tree."""
    notebook = json.loads((COLAB / "07_Phase7_B6_A5.ipynb").read_text(encoding="utf8"))
    cells = notebook["cells"]

    def src(i):
        return "".join(cells[i]["source"])

    def put(i, content):
        code = textwrap.dedent(content).strip() + "\n"
        if cells[i]["cell_type"] == "code":
            ast.parse(code)
            cells[i].update(outputs=[], execution_count=None)
        cells[i]["source"] = code.splitlines(True)

    put(
        0,
        """
    # 07b · B6 v2 dan ablasi A5 pada dev
    Gunakan runtime GPU baru (A100 untuk menyamai 07, atau L4) dan Drive yang sama dengan 06b.
    Jalankan semua sel berurutan. Tidak perlu menjalankan ulang 07 atau melatih adapter.
    Qwen memilih aksi dari daftar berbasis pertanyaan dan metadata. B4 current dijalankan ulang
    bersama keempat kondisi A5. Total 240 item-run. Jika runtime terputus, mulai sesi baru.
    Arsip 07 tetap terpisah. Hasil ini eksploratif karena v2 dirancang setelah audit dev.
    """,
    )
    put(1, 'PARENT_ARM = "b4_current"\nPARENT = "b4"\nPLANNER = "none"')
    put(
        2,
        src(2)
        .replace(BASE, V1)
        .replace("siram7", "siram7b")
        .replace("work7", "work7b")
        .replace("phase7_a5", "phase7b_a5")
        .replace("Fase 7,", "Fase 7b,")
        .replace("notebook 07'", "notebook 07b'"),
    )
    patch = source_diff(V1, V2_FILES, revision=None)
    digest = hashlib.sha256(patch.encode()).hexdigest()
    lines = "\n".join("    " + repr(line) for line in patch.splitlines(True))
    put(
        3, f"# Diff B6 v2 dari revisi 07\nPATCH = (\n{lines}\n)\nPATCH_SHA = {digest!r}"
    )
    put(
        4,
        src(4)
        + """
PROVENANCE.update(agent_version="v2", experiment="phase7b_a5")
""",
    )
    put(
        8,
        src(8)
        .replace("phase7_a5", "phase7b_a5")
        .replace("'phase': '7'", "'phase': '7b'"),
    )
    put(9, src(9).replace("'--parent',PARENT", "'--version','v2','--parent',PARENT"))
    report = src(11).replace("phase7_a5_summary.json", "phase7b_a5_summary.json")
    put(
        11,
        report.replace(
            "shutil.copyfile(ARCHIVE/name, MANIFESTS/name)",
            """
assert report['agent_version']=='v2' and report['split']=='dev' and report['dev_sha256']==DEV_SHA
# Audit offline, tanpa pemanggilan model atau akses test.
subprocess.run([sys.executable,'scripts/audit_phase7_a5.py',str(out),'--output',str(ARCHIVE/'audit')],
               cwd=REPO,check=True)
report['audit']=read(ARCHIVE/'audit'/'trace_audit.json')
report['technical_issues']={k:{n:v for n,v in arm['cost'].items() if n.startswith('n_') and v}
                            for k,arm in report['arms'].items()}
for k,arm in report['arms'].items():
    for n in ['budget_overrun_rate','controller_errors']:
        if arm.get('tools',{}).get(n):
            report['technical_issues'][k][n]=arm['tools'][n]
report['technical_ok']=not any(report['technical_issues'].values())
print('Pemeriksaan teknis', report['technical_ok'],report['technical_issues'])
save(ARCHIVE/name,report)
shutil.copyfile(ARCHIVE/name, MANIFESTS/name)""",
        ),
    )
    assert (
        V1 in src(2) and "'--version','v2'" in src(9) and "report['audit']" in src(11)
    )
    return json.dumps(notebook, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true")
    if parser.parse_args().v2:
        (COLAB / V2_NAME).write_text(build_v2(), encoding="utf8", newline="\n")
    else:
        (COLAB / "07_Phase7_B6_A5.ipynb").write_text(
            build(), encoding="utf8", newline="\n"
        )
