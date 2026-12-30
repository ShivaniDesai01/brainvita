"""Synthetic transport/records tests. Does not load a trained model or use dataset images."""
import base64
import json
import tempfile
import threading
import urllib.request
import urllib.error
from pathlib import Path

from brainvita_web import App, make_server

PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aV7sAAAAASUVORK5CYII=")

class FakeInputError(ValueError):
    def __init__(self):
        self.code="unsupported_format"
        self.message="Synthetic test rejected invalid image."

class FakeEngine:
    """Test-only fixed response; never used by the running application."""
    def metadata(self):
        return {"model_name":"SYNTHETIC_TEST_ONLY","configuration_sha256":"test",
                "preprocessing":"P2_Normalization","calibrated_tumor_threshold":.3175}
    def predict_bytes(self,data,*,include_explanation,include_preview):
        if not data.startswith(b"\x89PNG\r\n\x1a\n"): raise FakeInputError()
        p=base64.b64encode(PNG).decode()
        mapinfo={"png_base64":p,"positive_attribution":True}
        return {"model":self.metadata(),"prediction":{"class":"glioma","tumor_flag":True,
                  "calibrated_tumor_probability":.9,"calibrated_class_probabilities":
                  {"glioma":.8,"meningioma":.05,"notumor":.1,"pituitary":.05}},
                "model_input_png_base64":p if include_preview else None,
                "explanation":{"tumor":mapinfo,"notumor":mapinfo,"subtype":{**mapinfo,"label":"glioma"},
                               "notice":"Synthetic transport test only."} if include_explanation else None,
                "warnings":[],"elapsed_seconds":.01}
def run_tests():
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"records.sqlite3"
        app=App(FakeEngine(),FakeInputError,db)
        with make_server(app,0) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base=f"http://127.0.0.1:{server.server_port}"
            def req(path, method="GET",data=None,ct=None,extra=None,custom=True):
                h={"X-BrainVita-Request":"1"} if custom else {}
                if ct:h["Content-Type"]=ct
                if extra:h.update(extra)
                if isinstance(data,dict):data=json.dumps(data).encode()
                r=urllib.request.Request(base+path,data=data,method=method,headers=h)
                try: res=urllib.request.urlopen(r,timeout=10)
                except urllib.error.HTTPError as e:res=e
                with res:
                    b=res.read()
                    return res.status,(json.loads(b) if res.headers.get_content_type()=="application/json" else b)
            def check(name, condition):
                if not condition: raise AssertionError(name)
                print(name+": PASS",flush=True)
            try:
                check("Static application",req("/")[0]==200 and req("/style.css")[0]==200 and req("/app.js")[0]==200)
                check("Engine status",req("/api/status")[1]["ready"])
                check("Unknown route",req("/unknown")[0]==404)
                check("Untrusted Host",req("/api/status",extra={"Host":"example.com"})[0]==403)
                check("Cross-origin blocked",req("/api/predict?explain=1","POST",PNG,"application/octet-stream",{"Origin":"https://example.com"})[0]==403)
                check("Missing custom header blocked",req("/api/predict?explain=1","POST",PNG,"application/octet-stream",custom=False)[0]==403)
                check("Invalid content rejected",req("/api/predict?explain=1","POST",b"bad","application/octet-stream")[0]==422)
                check("Missing content rejected",req("/api/predict?explain=1","POST",b"","application/octet-stream")[0]==400)
                check("Invalid option rejected",req("/api/predict?explain=x","POST",PNG,"application/octet-stream")[0]==400)
                check("Wrong content type rejected",req("/api/predict?explain=1","POST",PNG,"image/png")[0]==415)
                status,r=req("/api/predict?explain=1","POST",PNG,"application/octet-stream")
                check("Prediction response with explanation",status==200 and r["explanation"] is not None and r["result_id"])
                status,r2=req("/api/predict?explain=0","POST",PNG,"application/octet-stream")
                check("Optional explanation omitted",status==200 and r2["explanation"] is None)
                check("No automatic records",req("/api/records")[1]["records"]==[])
                key=r["result_id"]
                check("Invalid case label rejected",req("/api/records","POST",{"case_label":" ","result_id":key},"application/json")[0]==400)
                check("Unknown result rejected",req("/api/records","POST",{"case_label":"Demo","result_id":"invalid"},"application/json")[0]==409)
                rec={"case_label":"Demo <script>","result_id":key,"predicted_class":"notumor"}
                status,rid=req("/api/records","POST",rec,"application/json")
                check("Explicit save",status==201 and rid["id"]==1)
                check("Duplicate save blocked",req("/api/records","POST",rec,"application/json")[0]==409)
                saved=req("/api/records")[1]["records"][0]
                check("Server-owned result fields",saved["predicted_class"]=="glioma" and saved["case_label"]=="Demo <script>" and "model_input_png_base64" not in saved)
                check("Persistent records",App(FakeEngine(),FakeInputError,db).records()[0]["id"]==1)
                check("Delete record",req("/api/records/1","DELETE")[0]==200 and req("/api/records")[1]["records"]==[])
                check("Delete nonexistent record",req("/api/records/1","DELETE")[0]==404)
                print("WEB APPLICATION SELF-TEST: PASSED (synthetic engine; no model or dataset access)",flush=True)
            finally:
                server.shutdown();thread.join(timeout=5)

if __name__=="__main__":run_tests()
