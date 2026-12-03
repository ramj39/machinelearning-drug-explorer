import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

st.sidebar.title("🔗 Navigation")
st.sidebar.markdown("[Go to ML Explorer](http://localhost:8501)")

st.title("💊 Reference Drug Explorer")

# Static dictionary of reference drugs
reference_drugs = {
    "Diphenhydramine (H1)": {
        "smiles": "CN(C)CCOC(C1=CC=CC=C1)C2=CC=CC=C2",
        "chembl": "CHEMBL941",
        "pubchem": "3100",
        "indication": "Antihistamine for allergies, anaphylaxis"
    },
    "Cetirizine (H1)": {
        "smiles": "O=C(O)C(CN1CCN(CC1)C2=CC=CC=C2)C3=CC=CC=C3Cl",
        "chembl": "CHEMBL1201580",
        "pubchem": "2678",
        "indication": "Second‑generation antihistamine for allergic rhinitis, urticaria"
    },
    "Ranitidine (H2)": {
        "smiles": "CN(C)C=C(NC=C)SCc1nc2c(nc1N)ccc(c2)OCCN(C)C",
        "chembl": "CHEMBL109",
        "pubchem": "6579",
        "indication": "H2 blocker for peptic ulcers, GERD"
    },
    "Gefitinib (EGFR)": {
        "smiles": "COC1=CC=CC=C1OC2=NC3=C(C=C(C=C3)F)N=C2NC4=CC=CC=C4",
        "chembl": "CHEMBL941",
        "pubchem": "123631",
        "indication": "EGFR inhibitor for non‑small cell lung cancer"
    },
    "Erlotinib (EGFR)": {
        "smiles": "COC1=CC=CC=C1OC2=NC3=C(C=C(C=C3)C)N=C2NC4=CC=CC=C4",
        "chembl": "CHEMBL941",
        "pubchem": "123631",
        "indication": "EGFR inhibitor for non‑small cell lung cancer"
    },
    "Etoricoxib (COX-2)": {
    "smiles": "CC1=NC=C(C=C1)C1=C(C=C(Cl)C=N1)C1=CC=C(C=C1)S(C)(=O)=O",
    "chembl": "CHEMBL416146",
    "pubchem": "123619",
    "indication": "Symptomatic treatment of osteoarthritis, rheumatoid arthritis"
},
        "Aspirin (NSAID)": {
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "chembl": "CHEMBL25",
        "pubchem": "2244",
        "indication": "Pain, fever, inflammation, antiplatelet therapy"
    },

    "Paracetamol (Analgesic)": {
        "smiles": "CC(=O)NC1=CC=C(O)C=C1",
        "chembl": "CHEMBL112",
        "pubchem": "1983",
        "indication": "Pain and fever"
    },

    "Ibuprofen (NSAID)": {
        "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "chembl": "CHEMBL521",
        "pubchem": "3672",
        "indication": "Pain, inflammation, arthritis"
    },

    "Diclofenac (NSAID)": {
        "smiles": "OC(=O)CC1=CC=CC=C1NC2=C(Cl)C=CC=C2Cl",
        "chembl": "CHEMBL139",
        "pubchem": "3033",
        "indication": "Pain and inflammatory disorders"
    },

    "Metformin (Antidiabetic)": {
        "smiles": "CN(C)C(=N)NC(=N)N",
        "chembl": "CHEMBL1431",
        "pubchem": "4091",
        "indication": "Type 2 diabetes mellitus"
    },

    "Amlodipine (Calcium Channel Blocker)": {
        "smiles": "CCOC(=O)C1=C(C)NC(C)=C(C1C2=CC=CC=C2Cl)C(=O)OC",
        "chembl": "CHEMBL1308",
        "pubchem": "2162",
        "indication": "Hypertension and angina"
    },

    "Atorvastatin (Statin)": {
        "smiles": "CC(C)C1=C(C(=O)NC2=CC=CC=C2)N(CC3=CC=CC=C3)C=C1",
        "chembl": "CHEMBL1487",
        "pubchem": "60823",
        "indication": "Hypercholesterolemia"
    },

    "Losartan (ARB)": {
        "smiles": "CC1=NN(N=N1)CC2=CC=C(C=C2)C3=CC=CC=C3Cl",
        "chembl": "CHEMBL580",
        "pubchem": "3961",
        "indication": "Hypertension"
    },

    "Omeprazole (PPI)": {
        "smiles": "COC1=CC=C(C=C1)S(=O)CC2=NC3=C(N2)C=CC=C3OC",
        "chembl": "CHEMBL1503",
        "pubchem": "4594",
        "indication": "GERD and peptic ulcer disease"
    },

    "Amoxicillin (Antibiotic)": {
        "smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)C(N)=O)C(=O)N2[C@H]1C(O)=O",
        "chembl": "CHEMBL1082",
        "pubchem": "33613",
        "indication": "Bacterial infections"
    },

    "Ciprofloxacin (Antibiotic)": {
        "smiles": "CC1CN(CCN1)C2=NC3=C(C=CC(=C3C(=O)C(=O)O)F)N=C2",
        "chembl": "CHEMBL8",
        "pubchem": "2764",
        "indication": "Broad-spectrum antibiotic"
    },

    "Fluoxetine (SSRI)": {
        "smiles": "CNCCC(OCC1=CC=CC=C1)C2=CC=C(C=C2)F",
        "chembl": "CHEMBL41",
        "pubchem": "3386",
        "indication": "Depression and anxiety disorders"
    },

    "Diazepam (Benzodiazepine)": {
        "smiles": "CN1C(=O)CN=C(C2=CC=CC=C2Cl)C3=CC=CC=C31",
        "chembl": "CHEMBL12",
        "pubchem": "3016",
        "indication": "Anxiety, seizures, muscle spasm"
   
}
}

# Dropdown for drug selection
selected_drug = st.selectbox("Select a reference drug:", list(reference_drugs.keys()))

drug_info = reference_drugs[selected_drug]

st.subheader(f"📌 {selected_drug}")
st.write(f"**Therapeutic use:** {drug_info['indication']}")
st.write(f"**SMILES:** {drug_info['smiles']}")

# Links
st.markdown(f"🔗 [ChEMBL page](https://www.ebi.ac.uk/chembl/compound_report_card/{drug_info['chembl']}/)")
st.markdown(f"🔗 [PubChem page](https://pubchem.ncbi.nlm.nih.gov/compound/{drug_info['pubchem']})")

# 2D structure
mol = Chem.MolFromSmiles(drug_info["smiles"])
if mol:
    img = Draw.MolToImage(mol, size=(300,300))
    st.image(img, caption=f"Structure of {selected_drug}")
st.markdown("[go to ml app](https://machinelearning-drug-explorer-lfacmax6efesnnzjzbedht.streamlit.app/)")
