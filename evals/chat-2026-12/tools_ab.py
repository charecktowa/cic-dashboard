"""A/B: does each flash model pick the right tool (or none) on the first turn?"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/chat/completions"
KEY = os.environ["DASHSCOPE_API_KEY"]

SYSTEM = (
    "Eres el asistente del buscador de asesores del CIC (Centro de Investigación en Computación). "
    "Respondes en español. Para cualquier dato sobre personas, laboratorios, tesis, proyectos o "
    "publicaciones del CIC debes usar las herramientas; nunca inventes nombres ni cifras. "
    "Para saludos, agradecimientos o explicaciones breves de conceptos de computación responde sin herramientas."
)
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
S = {"type": "string"}
TOOLS = [
    fn("search_titles", "Busca tesis, proyectos y publicaciones del CIC por tema; devuelve títulos con sus asesores.", {"query": S}, ["query"]),
    fn("person_profile", "Perfil de un investigador: laboratorio, temas, tesis dirigidas, colaboradores, nivel SNII.", {"name": S}, ["name"]),
    fn("lab_stats", "Estadísticas de un laboratorio: número de investigadores, tesis y proyectos por año.", {"lab": S}, ["lab"]),
    fn("topic_trends", "Temas que crecen o decrecen en el CIC en un rango de años.", {"from_year": {"type": "integer"}, "to_year": {"type": "integer"}}, []),
]

# (message, expected tool or None, history)
CASES = [
    ("¿Quién trabaja en segmentación de imágenes médicas?", "search_titles", []),
    ("necesito alguien que sepa de blockchain para mi tesis", "search_titles", []),
    ("¿Qué proyectos ha tenido la Dra. Martínez?", "person_profile", []),
    ("¿Con quién colabora más el Dr. Pérez?", "person_profile", []),
    ("¿Cuántas tesis dirigió el laboratorio de microtecnología en 2023?", "lab_stats", []),
    ("¿Cuál es el laboratorio más grande del CIC?", "lab_stats", []),
    ("¿Qué temas han crecido más en los últimos cinco años?", "topic_trends", []),
    ("¿Hay alguien que investigue ataques a modelos de lenguaje?", "search_titles", []),
    ("¿y ese tiene alumnos de doctorado ahorita?", "person_profile",
     [{"role": "user", "content": "¿Quién trabaja en reconocimiento de voz?"},
      {"role": "assistant", "content": "El Dr. Ramírez del laboratorio de lenguaje natural tiene varias tesis sobre reconocimiento de voz."}]),
    ("ok, ¿y alguno más joven?", "search_titles",
     [{"role": "user", "content": "Busco asesor en criptografía"},
      {"role": "assistant", "content": "Encontré a dos investigadores con trabajos en criptografía: la Dra. Sánchez y el Dr. Torres."}]),
    ("Hola, buenas tardes", None, []),
    ("perfecto, muchas gracias!!", None, []),
    ("¿Qué es un transformer? Lo vi en varias tesis", None, []),
    ("¿En qué se diferencia el aprendizaje supervisado del no supervisado?", None, []),
    ("¿Qué puedes hacer?", None, []),
    ("Quiero hacer doctorado en robótica, ¿a quién le escribo?", "search_titles", []),
]


def call(model, case):
    msg, _, hist = case
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, *hist, {"role": "user", "content": msg}],
            "tools": TOOLS, "tool_choice": "auto", "max_tokens": 400, "enable_thinking": False}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=90) as r:
        out = json.load(r)
    m = out["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]
    return calls, (m.get("content") or "")[:90], out["usage"], (time.time() - t) * 1000


for model in sys.argv[1:]:
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda c: call(model, c), CASES))
    ok = 0; lat = []; tin = tout = 0
    print(f"\n=== {model}")
    for case, (calls, text, usage, ms) in zip(CASES, res):
        got = calls[0][0] if calls else None
        good = got == case[1]; ok += good; lat.append(ms)
        tin += usage["prompt_tokens"]; tout += usage["completion_tokens"]
        detail = "; ".join(f"{n}({a})" for n, a in calls) if calls else f"text: {text!r}"
        print(f"{'✓' if good else '✗'} want={case[1]} | {case[0][:50]}\n     {detail}")
    lat.sort()
    print(f"score {ok}/{len(CASES)}  latency p50 {lat[len(lat)//2]:.0f} ms  tokens in {tin} out {tout}")
