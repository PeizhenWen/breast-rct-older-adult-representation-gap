#!/usr/bin/env python3
"""
Step 0b: Download & Verify Augmented Official Open-Access Datasets for Article 11 (B10)
1. WHO/IARC GLOBOCAN 2024 v1.1 official female breast cancer age-stratified incidence & mortality (batch query)
2. ClinicalTrials.gov API v2 location/country & design metadata for all 1,574 Phase III breast trials
3. cBioPortal METABRIC sample table & MSK-CHORD 2024 breast sample + baseline tumor-site & diagnosis timelines
4. OpenFDA Drugs@FDA full review PDF inventory + OpenFDA USPI labels (Section 8.5 Geriatric Use & Section 14)
"""
import gzip
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
HDR = {"User-Agent": "Mozilla/5.0 (Academic Research Audit; B10)"}


def fetch_bytes(url: str, timeout: int = 45, retries: int = 3) -> bytes:
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (i + 1))
    raise last_err


def fetch_json(url: str, timeout: int = 45):
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def download_globocan_2024():
    print("[1/4] Fetching WHO/IARC GLOBOCAN 2024 v1.1 (batch API)...", flush=True)
    out = RAW_DIR / "validation/globocan_2024_breast_age_strata.json"
    pops = [
        (900, "World", "Global"),
        (905, "Northern America", "Continent"),
        (908, "Europe", "Continent"),
        (935, "Asia", "Continent"),
        (904, "Latin America and the Caribbean", "Continent"),
        (903, "Africa", "Continent"),
        (909, "Oceania", "Continent"),
        (906, "Eastern Asia", "UN Region"),
        (920, "South-Eastern Asia", "UN Region"),
        (921, "South Central Asia", "UN Region"),
        (922, "Western Asia", "UN Region"),
        (987, "High income", "World Bank"),
        (988, "Upper middle income", "World Bank"),
        (989, "Lower middle income", "World Bank"),
        (990, "Low income", "World Bank"),
        (981, "Very high HDI", "HDI"),
        (982, "High HDI", "HDI"),
        (983, "Medium HDI", "HDI"),
        (984, "Low HDI", "HDI"),
        (840, "United States of America", "Country"),
        (156, "China", "Country"),
        (752, "Sweden", "Country"),
        (826, "United Kingdom", "Country"),
        (124, "Canada", "Country"),
    ]
    pop_str = "_".join(str(c) for c, _, _ in pops)
    age_queries = {
        "all": "",
        "lt65": "?ages_group=0_12",
        "65_74": "?ages_group=13_14",
        "0_74": "?ages_group=0_14",
        "ge65": "?ages_group=13_17",
    }
    meta_upd = fetch_json("https://canapi.iarc.who.int/api/globocan/v3/2024/meta/update/")

    # Fetch 10 batch requests (2 types x 5 age queries) in parallel
    def _one_batch(args):
        mtype, ak, qs = args
        url = f"https://canapi.iarc.who.int/api/globocan/v3/2024/data/rate/{mtype}/2/{pop_str}/20/{qs}"
        d = fetch_json(url, timeout=60)
        return mtype, ak, {int(r["country_code"]): r for r in d.get("dataset", [])}

    tasks = [(mtype, ak, qs) for mtype in (0, 1) for ak, qs in age_queries.items()]
    grid = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for mtype, ak, mapping in ex.map(_one_batch, tasks):
            grid[(mtype, ak)] = mapping
            print(f"  GLOBOCAN batch type={mtype} age={ak}: {len(mapping)} pops", flush=True)

    records = []
    for code, label, group in pops:
        rec = {"population_code": code, "label": label, "grouping": group}
        for measure_name, mtype in [("incidence", 0), ("mortality", 1)]:
            m_data = {}
            for ak in age_queries:
                d = grid[(mtype, ak)][code]
                m_data[ak] = {
                    "cases": int(d["total"]),
                    "pop": int(d["total_pop"]),
                    "asr": float(d["asr"]),
                    "crude_rate": float(d["crude_rate"]),
                }
            assert m_data["lt65"]["cases"] + m_data["65_74"]["cases"] == m_data["0_74"]["cases"], f"Mismatch 0_74 {label}"
            assert m_data["lt65"]["cases"] + m_data["ge65"]["cases"] == m_data["all"]["cases"], f"Mismatch all {label}"
            ge75_cases = m_data["all"]["cases"] - m_data["0_74"]["cases"]
            assert ge75_cases == m_data["ge65"]["cases"] - m_data["65_74"]["cases"], f"Mismatch ge75 {label}"
            ge75_pop = m_data["all"]["pop"] - m_data["0_74"]["pop"]
            m_data["ge75"] = {
                "cases": ge75_cases,
                "pop": ge75_pop,
                "crude_rate": round(ge75_cases / ge75_pop * 100000, 2) if ge75_pop > 0 else 0.0,
            }
            tot = m_data["all"]["cases"]
            m_data["shares"] = {
                "lt65_pct": round(m_data["lt65"]["cases"] / tot * 100, 4),
                "65_74_pct": round(m_data["65_74"]["cases"] / tot * 100, 4),
                "ge65_pct": round(m_data["ge65"]["cases"] / tot * 100, 4),
                "ge75_pct": round(m_data["ge75"]["cases"] / tot * 100, 4),
            }
            rec[measure_name] = m_data
        records.append(rec)
    payload = {
        "source": "WHO / IARC Global Cancer Observatory (GLOBOCAN 2024 v1.1)",
        "api_base": "https://canapi.iarc.who.int/api/globocan/v3/2024/",
        "latest_release": meta_upd[-1],
        "cancer": {"code": 20, "label": "Breast", "sex": 2, "sex_label": "Female"},
        "populations": records,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Saved {out.name}: {len(records)} populations verified.", flush=True)
    for r in records[:15]:
        inc = r["incidence"]["shares"]
        mort = r["mortality"]["shares"]
        print(f"    {r['label']:32s} | Inc >=65={inc['ge65_pct']:5.2f}%, >=75={inc['ge75_pct']:5.2f}% | Mort >=65={mort['ge65_pct']:5.2f}%, >=75={mort['ge75_pct']:5.2f}%", flush=True)


def download_ctgov_locations():
    print("\n[2/4] Fetching ClinicalTrials.gov v2 locations & metadata for all 1,574 Phase III trials...", flush=True)
    out = RAW_DIR / "primary/ctgov_phase3_breast_locations.json.gz"
    ct = pd.read_csv(RAW_DIR / "primary/ctgov_phase3_breast_all.csv")
    target_ids = set(ct["nctId"].dropna().astype(str))
    fields = "NCTId,LocationCountry,LeadSponsorClass,StartDate,Phase,StudyType,OverallStatus,EnrollmentCount,Condition,Keyword"
    base_url = f"https://clinicaltrials.gov/api/v2/studies?query.cond=Breast+Cancer&filter.advanced=AREA[Phase]PHASE3&fields={fields}&pageSize=1000"
    found = {}
    page_token = None
    while True:
        u = base_url + (f"&pageToken={urllib.parse.quote(page_token)}" if page_token else "")
        d = fetch_json(u)
        for st in d.get("studies", []):
            ps = st.get("protocolSection", {})
            nct = ps.get("identificationModule", {}).get("nctId")
            if nct in target_ids:
                locs = ps.get("contactsLocationsModule", {}).get("locations", [])
                countries = sorted(set(loc.get("country", "") for loc in locs if loc.get("country")))
                found[nct] = {
                    "nctId": nct,
                    "countries": countries,
                    "n_sites": len(locs),
                    "n_countries": len(countries),
                    "phases": ps.get("designModule", {}).get("phases", []),
                    "studyType": ps.get("designModule", {}).get("studyType"),
                    "conditions": ps.get("conditionsModule", {}).get("conditions", []),
                }
        page_token = d.get("nextPageToken")
        if not page_token:
            break
    missing = sorted(target_ids - set(found.keys()))
    print(f"  Matched {len(found)}/{len(target_ids)} via paginated search; fetching {len(missing)} missing...", flush=True)
    for nct in missing:
        try:
            st = fetch_json(f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields={fields}")
            ps = st.get("protocolSection", {})
            locs = ps.get("contactsLocationsModule", {}).get("locations", [])
            countries = sorted(set(loc.get("country", "") for loc in locs if loc.get("country")))
            found[nct] = {
                "nctId": nct,
                "countries": countries,
                "n_sites": len(locs),
                "n_countries": len(countries),
                "phases": ps.get("designModule", {}).get("phases", []),
                "studyType": ps.get("designModule", {}).get("studyType"),
                "conditions": ps.get("conditionsModule", {}).get("conditions", []),
            }
        except Exception as e:
            print(f"    Warn {nct}: {e}", flush=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(found, f)
    print(f"  Saved {out.name}: {len(found)}/{len(target_ids)} trials with location & country data.", flush=True)


def download_cbioportal_t0():
    print("\n[3/4] Downloading cBioPortal METABRIC sample + MSK-CHORD sample & baseline timelines...", flush=True)
    mb_s_bytes = fetch_bytes("https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_metabric/data_clinical_sample.txt")
    mb_s_out = RAW_DIR / "validation/brca_metabric_clinical_sample.tsv"
    mb_s_out.write_bytes(mb_s_bytes)
    mb_s = pd.read_csv(io.BytesIO(mb_s_bytes), sep="\t", comment="#")
    print(f"  METABRIC sample saved: shape={mb_s.shape}", flush=True)

    mc_p = pd.read_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_patient.tsv", sep="\t", comment="#")
    bc_pids = set(mc_p["PATIENT_ID"].astype(str))

    mc_s_bytes = fetch_bytes("https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024/data_clinical_sample.txt")
    mc_s = pd.read_csv(io.BytesIO(mc_s_bytes), sep="\t", comment="#", low_memory=False)
    mc_s_bc = mc_s[mc_s["PATIENT_ID"].astype(str).isin(bc_pids)].copy()
    mc_s_bc.to_csv(RAW_DIR / "validation/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", index=False)
    print(f"  MSK-CHORD breast sample saved: rows={len(mc_s_bc)}, unique_pts={mc_s_bc['PATIENT_ID'].nunique()}", flush=True)

    ts_bytes = fetch_bytes("https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024/data_timeline_tumor_sites.txt", timeout=90)
    ts = pd.read_csv(io.BytesIO(ts_bytes), sep="\t", low_memory=False)
    ts_bc = ts[ts["PATIENT_ID"].astype(str).isin(bc_pids)].copy()
    ts_bc.to_csv(RAW_DIR / "validation/msk_chord_2024_breast_timeline_tumor_sites.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"  MSK-CHORD breast tumor_sites saved: rows={len(ts_bc)}, unique_pts={ts_bc['PATIENT_ID'].nunique()}", flush=True)

    dx_bytes = fetch_bytes("https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024/data_timeline_diagnosis.txt", timeout=90)
    dx = pd.read_csv(io.BytesIO(dx_bytes), sep="\t", low_memory=False)
    dx_bc = dx[dx["PATIENT_ID"].astype(str).isin(bc_pids)].copy()
    dx_bc.to_csv(RAW_DIR / "validation/msk_chord_2024_breast_timeline_diagnosis.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"  MSK-CHORD breast diagnosis saved: rows={len(dx_bc)}, unique_pts={dx_bc['PATIENT_ID'].nunique()}", flush=True)


def download_openfda_drugs_and_labels():
    print("\n[4/4] Fetching OpenFDA Drugs@FDA full review PDFs & USPI labels...", flush=True)
    drugs = [
        ("ENHERTU", "trastuzumab deruxtecan", "ADC"),
        ("TRODELVY", "sacituzumab govitecan", "ADC"),
        ("KADCYLA", "ado-trastuzumab emtansine", "ADC"),
        ("DATROWAY", "datopotamab deruxtecan", "ADC"),
        ("IBRANCE", "palbociclib", "CDK4/6i"),
        ("KISQALI", "ribociclib", "CDK4/6i"),
        ("VERZENIO", "abemaciclib", "CDK4/6i"),
        ("PIQRAY", "alpelisib", "PI3K/AKT/SERD"),
        ("TRUQAP", "capivasertib", "PI3K/AKT/SERD"),
        ("ITOVEBI", "inavolisib", "PI3K/AKT/SERD"),
        ("ORSERDU", "elacestrant", "PI3K/AKT/SERD"),
        ("AFINITOR", "everolimus", "PI3K/AKT/SERD"),
        ("KEYTRUDA", "pembrolizumab", "ICI"),
        ("LYNPARZA", "olaparib", "PARPi/HER2-TKI"),
        ("TALZENNA", "talazoparib", "PARPi/HER2-TKI"),
        ("TUKYSA", "tucatinib", "PARPi/HER2-TKI"),
        ("NERLYNX", "neratinib", "PARPi/HER2-TKI"),
        ("MARGENZA", "margetuximab", "PARPi/HER2-TKI"),
        ("PERJETA", "pertuzumab", "PARPi/HER2-TKI"),
    ]
    all_reviews = {}
    all_labels = {}
    for brand, generic, drug_class in drugs:
        try:
            q = urllib.parse.quote(f'products.brand_name:"{brand}"')
            d = fetch_json(f"https://api.fda.gov/drug/drugsfda.json?search={q}&limit=5")
            apps_out = []
            for res in d.get("results", []):
                app_no = res.get("application_number")
                revs = []
                for sub in res.get("submissions", []):
                    stype = sub.get("submission_type")
                    snum = sub.get("submission_number")
                    sdate = sub.get("submission_status_date")
                    for doc in sub.get("application_docs", []):
                        dtype = doc.get("type", "")
                        if any(k in dtype.lower() for k in ["review", "label"]):
                            revs.append({
                                "submission": f"{stype}-{snum}",
                                "submission_date": sdate,
                                "type": dtype,
                                "title": doc.get("title", ""),
                                "date": doc.get("date", ""),
                                "url": doc.get("url", ""),
                            })
                apps_out.append({
                    "application_number": app_no,
                    "sponsor_name": res.get("sponsor_name"),
                    "docs_count": len(revs),
                    "review_docs": [r for r in revs if "review" in r["type"].lower()],
                    "latest_label": sorted([r for r in revs if "label" in r["type"].lower()], key=lambda x: x["date"])[-1] if any("label" in r["type"].lower() for r in revs) else None,
                })
            all_reviews[brand] = {"generic": generic, "drug_class": drug_class, "applications": apps_out}
            n_revs = sum(len(a["review_docs"]) for a in apps_out)
            print(f"  Drugs@FDA {brand:10s} ({drug_class:14s}): {len(apps_out)} apps, {n_revs} Review PDFs", flush=True)
        except Exception as e:
            print(f"  Drugs@FDA {brand} ERR: {e}", flush=True)

        try:
            q = urllib.parse.quote(f'openfda.brand_name:"{brand}"')
            ld = fetch_json(f"https://api.fda.gov/drug/label.json?search={q}&limit=1")
            lr = ld["results"][0]
            all_labels[brand] = {
                "generic": generic,
                "drug_class": drug_class,
                "effective_time": lr.get("effective_time"),
                "set_id": lr.get("set_id"),
                "geriatric_use": lr.get("geriatric_use", []),
                "clinical_studies": lr.get("clinical_studies", []),
                "adverse_reactions_len": sum(len(x) for x in lr.get("adverse_reactions", [])),
                "indications_and_usage": lr.get("indications_and_usage", []),
            }
        except Exception as e:
            print(f"  USPI Label {brand} ERR: {e}", flush=True)
        time.sleep(0.15)

    (RAW_DIR / "primary/drugsfda_all_breast_reviews.json").write_text(json.dumps(all_reviews, indent=2), encoding="utf-8")
    (RAW_DIR / "primary/openfda_breast_labels_uspi.json").write_text(json.dumps(all_labels, indent=2), encoding="utf-8")
    print(f"  Saved drugsfda_all_breast_reviews.json ({len(all_reviews)} drugs) and openfda_breast_labels_uspi.json ({len(all_labels)} USPIs).", flush=True)


if __name__ == "__main__":
    download_globocan_2024()
    download_ctgov_locations()
    download_cbioportal_t0()
    download_openfda_drugs_and_labels()
    print("\nALL AUGMENTED OPEN DATA DOWNLOADED SUCCESSFULLY.", flush=True)
