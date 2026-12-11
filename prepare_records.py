"""Build CAREMed input records from locally downloaded MIMIC and drug mappings.

The cohort selection and drug mapping follow the Carmen preprocessing workflow
(https://github.com/bit1029public/Carmen/tree/main/data).
"""

import argparse
import ast
import csv
import pickle
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import dill
import numpy as np
import pandas as pd


VISIT_KEYS = ["subject_id", "hadm_id"]
DDI_TYPES = ["Polypharmacy Side Effect", "Side Effect Name"]
DDI_DRUGS = ["STITCH 1", "STITCH 2"]


def find_table(raw_dir, mimic, name, module="hosp"):
    directories = (raw_dir,) if mimic == 3 else (raw_dir / module, raw_dir)
    names = (name.upper(),) if mimic == 3 else (name,)
    if mimic == 3 and name == "prescriptions":
        names += ("PRESCRIPTION",)
    for directory in directories:
        for stem in names:
            for suffix in (".csv.gz", ".csv"):
                path = directory / f"{stem}{suffix}"
                if path.is_file():
                    return path
    expected = directories[0] / f"{names[0]}.csv"
    raise FileNotFoundError(f"Expected {expected} or {expected}.gz")


def load_smiles(mapping_dir):
    csv_path = mapping_dir / "atc4_smiles.csv"
    if csv_path.is_file():
        rows = pd.read_csv(csv_path, usecols=["atc4", "smiles"], dtype=str).dropna()
        rows = rows.apply(lambda column: column.str.strip())
        rows = rows[rows["smiles"].ne("")]
        mapping = rows.groupby("atc4")["smiles"].agg(set).to_dict()
    else:
        path = next((mapping_dir / name for name in ("idx2SMILES.pkl", "ndc2SMILES.pkl")
                     if (mapping_dir / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Place atc4_smiles.csv or idx2SMILES.pkl in {mapping_dir}")
        with path.open("rb") as stream:
            mapping = SmilesUnpickler(stream).load()
    mapping = {code: structures for code, structures in mapping.items() if len(code) == 4 and structures}
    if not mapping:
        raise ValueError("The ATC4-to-SMILES mapping is empty.")
    return mapping


class SmilesUnpickler(pickle.Unpickler):
    """Read the reference dict of sets without loading arbitrary pickle globals."""

    def find_class(self, module, name):
        if (module, name) == ("builtins", "set"):
            return set
        if (module, name) == ("dill._dill", "_load_type"):
            return self.load_legacy_set_type
        raise pickle.UnpicklingError(f"Unsupported SMILES mapping type {module}.{name}")

    @staticmethod
    def load_legacy_set_type(name):
        if name == "set":
            return set
        raise pickle.UnpicklingError(f"Unsupported SMILES mapping type {name}")


def prepare_medications(raw_dir, mimic, mapping_dir, smiles):
    path = find_table(raw_dir, mimic, "prescriptions")
    med = pd.read_csv(path, dtype={"NDC" if mimic == 3 else "ndc": str})
    med.columns = med.columns.str.lower()
    if mimic == 3:
        time = "startdate"
        sort_keys = [*VISIT_KEYS, "icustay_id", time]
        unused = ["row_id", "drug_type", "drug_name_poe", "drug_name_generic",
                  "formulary_drug_cd", "prod_strength", "dose_val_rx", "dose_unit_rx",
                  "form_val_disp", "form_unit_disp", "gsn", "route", "enddate", "drug"]
    else:
        time = "starttime"
        sort_keys = [*VISIT_KEYS, time]
        unused = ["pharmacy_id", "stoptime", "drug_type", "drug", "gsn", "prod_strength",
                  "form_rx", "dose_val_rx", "dose_unit_rx", "form_val_disp", "form_unit_disp",
                  "doses_per_24_hrs", "route"]
        icu = pd.read_csv(find_table(raw_dir, mimic, "icustays", module="icu"), usecols=VISIT_KEYS)
        med = med[med["subject_id"].isin(icu["subject_id"]) & med["hadm_id"].isin(icu["hadm_id"])]

    med = med.loc[med["ndc"].ne("0")].drop(columns=unused, errors="ignore")
    med = med.ffill().dropna().drop_duplicates()
    med[time] = pd.to_datetime(med[time], format="%Y-%m-%d %H:%M:%S")
    med = med.sort_values(sort_keys)
    if mimic == 3:
        med = med.drop(columns="icustay_id").drop_duplicates()

    # Identify longitudinal patients before drug mapping, as in the original pipeline.
    visits_per_patient = med.groupby("subject_id")["hadm_id"].nunique()
    med = med[med["subject_id"].isin(visits_per_patient[visits_per_patient > 1].index)].copy()
    with (mapping_dir / "ndc2rxnorm_mapping.txt").open(encoding="utf-8-sig") as stream:
        ndc_to_rx = ast.literal_eval(stream.read())
    med["RXCUI"] = med["ndc"].map(ndc_to_rx)
    med["RXCUI"] = med["RXCUI"].replace("", np.nan)
    med = med.dropna(subset=["RXCUI"])
    med["RXCUI"] = med["RXCUI"].astype("int64")
    rx_to_atc = pd.read_csv(mapping_dir / "ndc2atc_level4.csv", usecols=["RXCUI", "ATC5"])
    rx_to_atc = rx_to_atc.drop_duplicates(subset="RXCUI")
    med = med.drop(columns="ndc").merge(rx_to_atc, on="RXCUI").drop(columns="RXCUI")
    med["ATC5"] = med["ATC5"].str[:4]
    med = med.rename(columns={"ATC5": "medication"}).drop_duplicates()
    med = med[med["medication"].isin(smiles)]
    return most_common(med, "medication", 300)


def most_common(table, column, limit):
    counts = table.groupby(column).size().sort_values(ascending=False)
    return table[table[column].isin(counts.index[:limit])]


def prepare_codes(raw_dir, mimic, table):
    source_code = "ICD9_CODE" if mimic == 3 else "icd_code"
    frame = pd.read_csv(find_table(raw_dir, mimic, table), dtype={source_code: str})
    frame.columns = frame.columns.str.lower()
    frame = frame.rename(columns={source_code.lower(): "icd_code"})
    if table == "diagnoses_icd":
        frame = frame.dropna().drop(columns=["seq_num", "row_id"], errors="ignore")
        frame = frame.drop_duplicates().sort_values(VISIT_KEYS)
        return most_common(frame, "icd_code", 2000)
    frame = frame.drop(columns=["chartdate", "row_id"], errors="ignore").drop_duplicates()
    frame = frame.dropna(subset=[*VISIT_KEYS, "icd_code"]).sort_values([*VISIT_KEYS, "seq_num"])
    return frame.drop(columns="seq_num").drop_duplicates()


def build_records(raw_dir, mimic, medications):
    diagnoses = prepare_codes(raw_dir, mimic, "diagnoses_icd")
    procedures = prepare_codes(raw_dir, mimic, "procedures_icd")
    diagnoses = diagnoses.groupby(VISIT_KEYS)["icd_code"].unique().rename("diagnosis")
    procedures = procedures.groupby(VISIT_KEYS)["icd_code"].unique().rename("procedure")
    medications = medications.groupby(VISIT_KEYS)["medication"].unique()
    visits = diagnoses.to_frame().join(medications, how="inner").join(procedures, how="inner").reset_index()

    admissions = pd.read_csv(find_table(raw_dir, mimic, "admissions"))
    admissions.columns = admissions.columns.str.lower()
    admissions = admissions[[*VISIT_KEYS, "admittime"]].dropna()
    visits = visits.merge(admissions, on=VISIT_KEYS)
    visits["admittime"] = pd.to_datetime(visits["admittime"], format="%Y-%m-%d %H:%M:%S")
    if visits.empty:
        raise ValueError("No visits remain after joining diagnoses, procedures, mapped prescriptions and admissions.")

    vocab = {}
    fields = [("diag_voc", "diagnosis"), ("pro_voc", "procedure"), ("med_voc", "medication")]
    for key, column in fields:
        codes = list(dict.fromkeys(code for row in visits[column] for code in row))
        vocab[key] = SimpleNamespace(idx2word=dict(enumerate(codes)),
                                     word2idx={code: idx for idx, code in enumerate(codes)})

    records = []
    columns = [column for _, column in fields]
    lookups = [vocab[key].word2idx for key, _ in fields]
    for _, patient in visits.groupby("subject_id", sort=False):
        admissions = patient.sort_values("admittime")[columns]
        patient_record = []
        for codes in admissions.itertuples(index=False, name=None):
            admission = [[lookup[code] for code in group] for lookup, group in zip(lookups, codes)]
            patient_record.append(admission)
        records.append(patient_record)
    return records, vocab


def build_adjacencies(records, medication_indices, mapping_dir):
    size = len(medication_indices)
    ehr_adj = np.zeros((size, size))
    for patient in records:
        for _, _, medications in patient:
            for left, right in combinations(medications, 2):
                ehr_adj[left, right] = ehr_adj[right, left] = 1

    cid_to_med = defaultdict(set)
    with (mapping_dir / "drug-atc.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = (row for row in csv.reader(stream) if row)
        for cid, *atcs in rows:
            cid_to_med[cid].update(medication_indices[atc[:4]] for atc in atcs
                                   if atc[:4] in medication_indices)

    interactions = pd.read_csv(mapping_dir / "drug-DDI.csv", usecols=DDI_TYPES + DDI_DRUGS)
    # Match the reference's 40 least frequent side-effect categories.
    counts = interactions.groupby(DDI_TYPES).size().sort_values(ascending=False)
    side_effects = counts.tail(40).index.get_level_values("Side Effect Name")
    pairs = interactions.loc[interactions["Side Effect Name"].isin(side_effects), DDI_DRUGS].drop_duplicates()
    ddi_adj = np.zeros((size, size))
    for cid_a, cid_b in pairs.itertuples(index=False, name=None):
        for left in cid_to_med[cid_a]:
            for right in cid_to_med[cid_b]:
                if left != right:
                    ddi_adj[left, right] = ddi_adj[right, left] = 1
    return ehr_adj, ddi_adj


def prepare_records(mimic, raw_dir, mapping_dir, output_dir):
    smiles = load_smiles(mapping_dir)
    medications = prepare_medications(raw_dir, mimic, mapping_dir, smiles)
    records, vocab = build_records(raw_dir, mimic, medications)
    medication_indices = vocab["med_voc"].word2idx
    ehr_adj, ddi_adj = build_adjacencies(records, medication_indices, mapping_dir)
    artifacts = {
        "records_final.pkl": records,
        "voc_final.pkl": vocab,
        "ehr_adj_final.pkl": ehr_adj,
        "ddi_A_final.pkl": ddi_adj,
        "ndc2SMILES.pkl": {code: smiles[code] for code in medication_indices},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in artifacts.items():
        with (output_dir / filename).open("wb") as stream:
            dill.dump(data, stream)
    visit_count = sum(map(len, records))
    print(f"Prepared {len(records):,} patients and {visit_count:,} visits in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic", type=int, choices=(3, 4), required=True)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Root of the official MIMIC download")
    parser.add_argument("--mapping-dir", type=Path, required=True, help="Directory with the drug mapping files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for locally generated inputs")
    args = parser.parse_args()
    try:
        prepare_records(args.mimic, args.raw_dir, args.mapping_dir, args.output_dir)
    except (FileNotFoundError, ValueError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")


if __name__ == "__main__":
    main()
