import pandas as pd
from process_parameters import _multi_hot, SOLVENT_KEYWORDS

def test_rare_flag_next_to_kept_flag_sets_other():
    s = pd.Series(["Chloroform", "Chloroform + TFE",
                   "Chloroform + DMSO", "Chloroform + DMSO"])
    out = _multi_hot(s, SOLVENT_KEYWORDS, "organic_solvent", min_count=2)
    assert out.loc[1, "organic_solvent_other"] == 1      # TFE only once
    assert out.loc[0, "organic_solvent_other"] == 0
    assert out.loc[2, "organic_solvent_dmso"] == 1       # DMSO kept (2 rows)
    assert not out.iloc[1].equals(out.iloc[2])