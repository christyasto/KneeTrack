"""Assemble release evidence around the two fixed-name Colab model artifacts."""
import argparse
import json
from pathlib import Path

from .bundle import (MODEL_FILES, admit_release, artifact_json_schema, code_hashes, load_models, run_parity, runtime_versions)
from .common import digest_json, read_json, sha256_file, write_json
from .schemas import DecisionPolicy, Preprocessing, Provenance
from .settings import Settings


def verify(settings, model_hashes):
    root=settings.release_dir
    bundle=load_models(root,model_hashes)
    completed=run_parity(bundle,root,settings)
    report={"model_hashes":model_hashes,"code_hashes":code_hashes(),"runtime_versions":runtime_versions(),
            "fixtures":completed,"passed":True}
    write_json(root/"full-parity.json",report)
    return {"passed":True,"fixtures":completed,"report_sha256":sha256_file(root/"full-parity.json")}


def approve(settings, model_hashes, operator, reference, image, evidence_index, reviewed=False):
    if not reviewed:
        raise ValueError("Review the scientific evidence before recording approval")
    if "sha256:" not in image or len(image.rsplit("sha256:",1)[-1])!=64:
        raise ValueError("Supply an observed immutable app image reference with its digest")
    root=settings.release_dir
    if (root/"approval.json").exists():
        raise ValueError("A release is immutable. Assemble another release directory instead")
    bundle=load_models(root,model_hashes)
    outcome=verify(settings,model_hashes)
    approval={
        "release_id":bundle["bundle_id"],"approved_by":operator,"approval_reference":reference,
        "purpose":"scientific_release","scientific_evidence_reviewed":True,
        "model_hashes":model_hashes,"code_hashes":code_hashes(),"runtime_versions":runtime_versions(),
        "preprocessing_hash":digest_json(bundle["preprocessing"]),"evidence_files":read_json(evidence_index,262144),
        "full_parity_sha256":outcome["report_sha256"],"image_reference":image}
    write_json(root/"approval.json",approval)
    try:
        admit_release(root,settings)
    except Exception:
        # Preserve a failed attempt for inspection, but never admit it.
        (root/"approval.json").rename(root/"approval.failed.json")
        raise
    return {"admitted":True,"bundle_id":bundle["bundle_id"],"model_hashes":model_hashes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("schema")
    check=commands.add_parser("verify")
    for role in MODEL_FILES:
        check.add_argument("--"+role+"-sha256",required=True)
    approval=commands.add_parser("approve")
    for name in ["classifier-sha256","regressor-sha256","operator","reference","image","evidence-index"]:
        approval.add_argument("--"+name,required=True)
    approval.add_argument("--reviewed-science",action="store_true")
    args=parser.parse_args()
    if args.command=="schema":
        output={"artifact":artifact_json_schema(),"filenames":MODEL_FILES,
                "preprocessing":Preprocessing.model_json_schema(),"decision_policy":DecisionPolicy.model_json_schema(),
                "provenance":Provenance.model_json_schema()}
    else:
        settings=Settings.from_env()
        hashes={filename:getattr(args,role+"_sha256") for role,filename in MODEL_FILES.items()}
        if args.command=="verify":output=verify(settings,hashes)
        else:output=approve(settings,hashes,args.operator,args.reference,args.image,args.evidence_index,args.reviewed_science)
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()

