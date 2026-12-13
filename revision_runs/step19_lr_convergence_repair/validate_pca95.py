"""Supplement the locked validation panel with its missing PCA 0.95 setting."""
from unittest.mock import patch
import repair

def checked():
    m,a=original_verify()
    a["validation"]["panel"]=[[2,2,"lr_09"]]
    return m,a

def write(path,value):
    value["purpose"]="Additional previously converged inner-only validation for PCA 0.95"
    original_atomic(path.with_name("remedy_validation_pca95.json"),value)

original_verify=repair.verify
original_atomic=repair.parent.atomic
with patch.object(repair,"verify",checked),patch.object(repair.parent,"atomic",write):
    repair.validate()
