"""Generate the OpenAPI and notebook configuration schemas from the source."""
import json
import secrets
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from knee_demo.app import create_app
from knee_demo.bundle import artifact_json_schema
from knee_demo.schemas import DecisionPolicy,Preprocessing,Provenance
from knee_demo.settings import Settings

app=create_app(Settings(Path(tempfile.gettempdir())/"unused-knee-schema-data",ROOT/"release",secrets.token_urlsafe(32)))
(ROOT/"docs").mkdir(exist_ok=True)
(ROOT/"docs"/"openapi.json").write_text(json.dumps(app.openapi(),indent=2),encoding="utf-8")
(ROOT/"docs"/"notebook-config.schema.json").write_text(json.dumps({
    "preprocessing":Preprocessing.model_json_schema(),
    "decision_policy":DecisionPolicy.model_json_schema(),
    "provenance":Provenance.model_json_schema()},indent=2),encoding="utf-8")
(ROOT/"docs"/"notebook-artifacts.schema.json").write_text(json.dumps(artifact_json_schema(),indent=2),encoding="utf-8")
print("Exported OpenAPI, notebook configuration and two-artifact schemas")

