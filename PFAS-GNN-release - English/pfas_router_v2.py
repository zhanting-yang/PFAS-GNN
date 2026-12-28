from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
def is_pfas(smiles: str) -> bool:
    """Rule v2: polyfluoro‑carbon (allow CHF2) + perfluoro‑aryl + dual fraction/count thresholds"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    n_f = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy == 0 or n_f == 0:
        return False
    fluoro_frac = n_f / n_heavy
    # ① Perfluoro‑aryl: pure carbon ring with F substitutions ≥ ring size‑1 (e.g., pentafluorophenyl)
    perfluoroaryl = False
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if all(a.GetSymbol() == "C" for a in ring_atoms) and len(ring_atoms) >= 5:
            f_cnt = sum(1 for a in ring_atoms
                        if any(nb.GetSymbol() == "F" for nb in a.GetNeighbors()))
            if f_cnt >= len(ring_atoms) ‑ 1:
                perfluoroaryl = True
                break
    # ② Count polyfluoro carbons: any carbon with ≥2 attached F atoms (including CHF2; no exclusion for H‑bearing carbons)
    n_polyfluoro_c = sum(
        1 for a in mol.GetAtoms()
        if a.GetSymbol() == "C"
        and sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "F") >= 2)
    if perfluoroaryl:
        return True
    if n_polyfluoro_c >= 3:          # PFOA‑type: multiple polyfluoro carbons
        return True
    if n_polyfluoro_c >= 1 and fluoro_frac >= 0.15:   # CF3/CHF2 + overall high fluorine fraction
        return True
    return False
if __name__ == "__main__":
    tests = {
        "PFOA(perfluorooctanoic acid)": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "PFOS": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "GenX": "O=C(O)C(F)(F)OC(F)(F)C(F)(F)F",
        "Fluorotelomer‑type (CHF2)": "FC(F)Oc1ccc(NC(=S)Nc2ccc(OC(F)F)cc2)cc1",
        "Pentafluorophenyl amide": "O=C(Nc1cccc(C(=O)Nc2c(F)c(F)c(F)c(F)c2F)c1)S(=O)(=O)c1ccccc1",
        "Metoprolol(drug)": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "Fluoxetine(CF3‑containing drug)": "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1",
        "Gallic acid(plant‑derived)": "C1=C(C=C(C(=C1O)O)O)C(=O)O",
    }
    for name, smi in tests.items():
        print(f"{name:22s} → {'PFAS' if is_pfas(smi) else 'non‑PFAS'}")