"""Document manually validated query parameters and cookie/CSRF contracts."""
def decorate_openapi(app):
    original = app.openapi

    def generate():
        document = original()
        document.setdefault("components", {}).setdefault("securitySchemes", {}).update({
            "SessionCookie": {"type":"apiKey","in":"cookie","name":"__Host-knee_session",
                              "description":"Issued by /auth/login; HttpOnly Secure SameSite=Lax. No bearer token."},
            "LoginChallenge": {"type":"apiKey","in":"cookie","name":"__Host-login_csrf",
                               "description":"Signed 10-minute challenge from GET /auth/login; copy its hidden form token to X-CSRF-Token."},
        })
        document["info"]["description"] = "R5 offline research demo. New analysis requires an approved model/raw adapter release; capabilities is authoritative."
        query_definitions = {
            "/v1/patients": {"limit":{"type":"integer","minimum":1,"maximum":100,"default":20},"cursor":{"type":"string"}},
            "/v1/sessions": {
                "patient_id":{"type":"string","format":"uuid","description":"Required for a physiotherapist; patient can select only self."},
                "status":{"type":"string","enum":["draft","uploading","upload_failed","verifying","processing","ready","rejected","failed","expired"]},
                "recorded_from":{"type":"string","format":"date-time","description":"Inclusive effective-time lower bound."},
                "recorded_to":{"type":"string","format":"date-time","description":"Exclusive effective-time upper bound."},
                "limit":{"type":"integer","minimum":1,"maximum":100,"default":20},"cursor":{"type":"string"}},
            "/v1/sessions/{identifier}/segments": {
                "side":{"type":"string","enum":["L","R"]},
                "exercise":{"type":"string","enum":["heel_slide","seated_knee_extension","sit_to_stand","none_detected"]},
                "exercise_status":{"type":"string","enum":["predicted","abstained"]},
                "segment_kind":{"type":"string","enum":["repetition_candidate","background_window"]},
                "limit":{"type":"integer","minimum":1,"maximum":500,"default":100},"cursor":{"type":"string"}},
        }
        for path, methods in document["paths"].items():
            for method, operation in methods.items():
                if not isinstance(operation, dict):
                    continue
                parameters = operation.setdefault("parameters", [])
                if path.startswith("/v1/") or path == "/auth/logout":
                    operation["security"] = [{"SessionCookie": []}]
                if method in ("post","put"):
                    if not any(p.get("name")=="X-CSRF-Token" for p in parameters):
                        parameters.append({"name":"X-CSRF-Token","in":"header","required":True,"schema":{"type":"string"},
                                           "description":"Same-origin CSRF token: pre-login challenge for login, /v1/me session token otherwise."})
                if path=="/auth/login" and method=="post":
                    operation["security"]=[{"LoginChallenge":[]}]
                if path=="/v1/sessions" and method=="post" and not any(p.get("name")=="Idempotency-Key" for p in parameters):
                    parameters.append({"name":"Idempotency-Key","in":"header","required":True,
                                       "schema":{"type":"string","minLength":1,"maxLength":180}})
                if method=="get" and path in query_definitions:
                    for name,schema in query_definitions[path].items():
                        if not any(p.get("name")==name for p in parameters):
                            parameters.append({"name":name,"in":"query","required":False,"schema":schema})
        return document

    app.openapi=generate

