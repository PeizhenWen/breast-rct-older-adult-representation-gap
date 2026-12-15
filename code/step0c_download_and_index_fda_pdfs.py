#!/usr/bin/env python3
"""
Step 0c: Download verified official FDA Drugs@FDA Phase III Breast Cancer Review PDFs
and convert to page-indexed text via `pdftotext -layout` for 100% verbatim, auditable
extraction of age-subgroup efficacy HRs and age-stratified Grade >=3 / SAE / discontinuation rates.
"""
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
PDF_DIR = BASE_DIR / "_WORK/01_raw_data/fda_reviews"
TXT_DIR = BASE_DIR / "_WORK/01_raw_data/fda_reviews_txt"
PDF_DIR.mkdir(parents=True, exist_ok=True)
TXT_DIR.mkdir(parents=True, exist_ok=True)
HDR = {"User-Agent": "Mozilla/5.0 (Academic Research Audit; study)"}

# Official FDA Drugs@FDA Breast Cancer Review PDFs (checked against Drugs@FDA openFDA API)
FDA_PDFS = [
    # ADCs
    ("ENHERTU_DB06_s028", "ADC", "Trastuzumab deruxtecan", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2025/761139Orig1s028.pdf"),
    ("ENHERTU_DB04_s021", "ADC", "Trastuzumab deruxtecan", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/761139Orig1s021.pdf"),
    ("ENHERTU_DB03_s011", "ADC", "Trastuzumab deruxtecan", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2026/761139%20Orig1s011.pdf"),
    ("DATROWAY_TB01", "ADC", "Datopotamab deruxtecan", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2025/761394Orig1s000MultidisciplineR.pdf"),
    ("KADCYLA_EMILIA_MedR", "ADC", "Trastuzumab emtansine", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2013/125427Orig1s000MedR.pdf"),
    ("KADCYLA_EMILIA_StatR", "ADC", "Trastuzumab emtansine", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2013/125427Orig1s000StatR.pdf"),
    # CDK4/6 inhibitors
    ("IBRANCE_PALOMA3_s002", "CDK4/6i", "Palbociclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2016/207103Orig1s002.pdf"),
    ("IBRANCE_PALOMA2_s004", "CDK4/6i", "Palbociclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2019/207103Orig1s004.pdf"),
    ("KISQALI_M2_Multi", "CDK4/6i", "Ribociclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/209092Orig1s000MultidisciplineR.pdf"),
    ("KISQALI_M3_M7_s001", "CDK4/6i", "Ribociclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2019/209092Orig1s001.pdf"),
    ("KISQALI_NATALEE_s018", "CDK4/6i", "Ribociclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/209092s018,209935s027MultidisciplineR.pdf"),
    ("VERZENIO_M2_Multi", "CDK4/6i", "Abemaciclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/208716Orig1s000MultidisciplineR.pdf"),
    ("VERZENIO_M3_Multi", "CDK4/6i", "Abemaciclib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2018/208855Orig1s000MultidisciplineR.pdf"),
    # PI3K / AKT / mTOR / Oral SERD
    ("PIQRAY_SOLAR1", "PI3K/AKT/SERD", "Alpelisib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2019/212526Orig1s000MultidisciplineR.pdf"),
    ("TRUQAP_CAPItello291", "PI3K/AKT/SERD", "Capivasertib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/218197Orig1s000MultidisciplineR.pdf"),
    ("ITOVEBI_INAVO120", "PI3K/AKT/SERD", "Inavolisib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/219249Orig1s000MultidisciplineR.pdf"),
    ("ORSERDU_EMERALD", "PI3K/AKT/SERD", "Elacestrant", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/217639Orig1s000MultidisciplineR.pdf"),
    ("INLURIYO_EMBER3", "PI3K/AKT/SERD", "Imlunestrant", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2025/218881Orig1s000MultidisciplineR.pdf"),
    ("AFINITOR_BOLERO2", "PI3K/AKT/SERD", "Everolimus", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2012/022334Orig1s016.pdf"),
    # ICI (check KEYTRUDA s096, s097 for KN-355 / KN-522!)
    ("KEYTRUDA_s096", "ICI", "Pembrolizumab", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/125514Orig1s096.pdf"),
    ("KEYTRUDA_s097", "ICI", "Pembrolizumab", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/125514Orig1s097.pdf"),
    # PARPi & HER2-TKI / Anti-HER2
    ("TALZENNA_EMBRACA", "PARPi/HER2-TKI", "Talazoparib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2018/211651Orig1s000MultidisciplineR.pdf"),
    ("TUKYSA_HER2CLIMB", "PARPi/HER2-TKI", "Tucatinib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2020/213411Orig1s000MultidisciplineR.pdf"),
    ("NERLYNX_ExteNET_Multi", "PARPi/HER2-TKI", "Neratinib", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/208051Orig1s000MultidisciplineR.pdf"),
    ("MARGENZA_SOPHIA", "PARPi/HER2-TKI", "Margetuximab", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2020/761150Orig1s000MultidisciplineR.pdf"),
    ("PERJETA_CLEOPATRA_MedR", "PARPi/HER2-TKI", "Pertuzumab", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2012/125409Orig1s000MedR.pdf"),
    ("PERJETA_APHINITY_s118", "PARPi/HER2-TKI", "Pertuzumab", "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/125409Orig1s118.pdf"),
]


def download_one(item):
    tag, cls, drug, url = item
    pdf_p = PDF_DIR / f"{tag}.pdf"
    txt_p = TXT_DIR / f"{tag}.txt"
    if not pdf_p.exists() or pdf_p.stat().st_size < 10000:
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                return (tag, "NOT_PDF", 0, 0)
            pdf_p.write_bytes(data)
        except Exception as e:
            return (tag, f"ERR:{e}", 0, 0)
    if not txt_p.exists() or txt_p.stat().st_size < 1000:
        subprocess.run(["pdftotext", "-layout", str(pdf_p), str(txt_p)], check=False)
    pages = txt_p.read_text(encoding="utf-8", errors="ignore").count("\x0c") if txt_p.exists() else 0
    return (tag, "OK", pdf_p.stat().st_size, pages)


def main():
    print(f"Downloading & indexing {len(FDA_PDFS)} official FDA Drugs@FDA Breast Cancer Review PDFs...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(download_one, FDA_PDFS):
            tag, st, sz, pg = res
            print(f"  [{st:8s}] {tag:26s} | {sz/1e6:6.2f} MB | {pg:4d} pages", flush=True)
            results.append({"tag": tag, "status": st, "bytes": sz, "pages": pg})
    (BASE_DIR / "_WORK/01_raw_data/primary/fda_reviews_download_log.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    ok = sum(1 for r in results if r["status"] == "OK")
    print(f"\nDONE: {ok}/{len(FDA_PDFS)} official FDA Review PDFs downloaded and text-indexed.", flush=True)


if __name__ == "__main__":
    main()
