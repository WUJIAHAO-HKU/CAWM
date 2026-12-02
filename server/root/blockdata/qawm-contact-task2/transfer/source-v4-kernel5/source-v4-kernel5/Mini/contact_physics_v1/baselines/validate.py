"""Validate BC admission without constructing native models or touching a GPU."""
import argparse
import json
from pathlib import Path
from .data import SuccessfulEpisodes


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True);p.add_argument("--output",required=True)
    p.add_argument("--validation-split",default="prediction_holdout")
    args=p.parse_args();report={"schema":"qawm-cube-baseline-admission-v1","gpu_access":False,"splits":{}}
    for split in ("train",args.validation_split):
        try:
            data=SuccessfulEpisodes(args.manifest,split,family="act")
            report["splits"][split]={"passed":True,"episodes":len(data.entries),"action_origins":len(data)}
        except (ValueError,KeyError,FileNotFoundError) as exc:
            report["splits"][split]={"passed":False,"reason":str(exc)}
    report["ready_for_BC"]=all(x["passed"] for x in report["splits"].values())
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["ready_for_BC"] else 2)


if __name__=="__main__":main()
