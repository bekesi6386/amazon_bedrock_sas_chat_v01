import os
import boto3
import streamlit as st

st.set_page_config(page_title="SAS Tudástár", page_icon="💻", layout="centered")
st.title("💻 Rendelet Tudástár")

# 1. Egyszerű jelszavas belépés külső felhasználóknak
APP_PASSWORD = os.environ["APP_PASSWORD"]
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    pwd = st.text_input("Belépési jelszó:", type="password")
    if st.button("Belépés", type="primary"):
        if pwd == APP_PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Hibás jelszó.")
    st.stop()

# 2. Bedrock kliens és modellbeállítások (Amazon Nova Micro)
REGION = os.environ.get("AWS_DEFAULT_REGION", "eu-north-1")
KB_ID = os.environ["BEDROCK_KB_ID"]
MODEL_ARN = os.environ["BEDROCK_MODEL_ARN"]

@st.cache_resource
def get_bedrock_client():
    return boto3.client("bedrock-agent-runtime", region_name=REGION)

client = get_bedrock_client()

PROMPT_TEMPLATE = """Beszélgetés egy kíváncsi Felhasználó és egy mesterséges intelligencia Asszisztens között. Az Asszisztens segítőkész, részletes és pontos válaszokat ad a Felhasználó kérdéseire, kizárólag magyar nyelven.

Ebben a munkamenetben a modell hozzáfér egy sor keresési találathoz és a felhasználó kérdéséhez. A feladatod, hogy a keresési találatokban szereplő információk alapján válaszolj. Ha nincs a találataid között releváns információ, akkor a saját tudsátáradat is igénybe veheted, de ezt minden esetben külön jelezned kell. Kövesd az alábbi irányelveket:

- Ha a keresési találatok nem tartalmaznak olyan információt, amellyel a kérdés megválaszolható, válaszolj a saját tudástáradból. Ha ott se találsz releváns és helyes információt, amiben biztos vagy, válaszolj pontosan így: "Sajnálom, nem találtam pontos választ a kérdésre a dokumentumokban és a saját tudásomban."
- Mindig adj hozzá hivatkozást a válaszodhoz a megfelelő szövegrészletet alátámasztó %[1]%, %[2]%, %[3]% stb. jelölőkkel.
- Mindig fűzz indoklást a válaszodhoz. A válasz legyen átfogó, és minden esetben tartalmazzon több példát is.
- A válaszod inkább legyen szájbarágós, hosszabb, mint tömör, de értelmetlen.

Alább található a felhasználó kérdéséhez visszakeresett szövegek listája. Olvasd el őket figyelmesen, majd kövesd az utasításaimat:

$search_results$

A fenti keresési találatok információit felhasználva válaszolj a felhasználó kérdésére. A válaszodban először hivatkozz a releváns forrásokra, majd vezesd le a következtetést és add meg a választ.

$output_format_instructions$

FONTOS: A teljes válaszodat KIZÁRÓLAG magyar nyelven írd meg, még akkor is, ha a fenti formázási utasítások angol nyelvűek!

A felhasználó kérdése:
$query$"""

# 3. Chat előzmények és lekérdezés
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Források: " + ", ".join(msg["sources"]))

if query := st.chat_input("Írd be a kérdésedet..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Keresés a dokumentumokban..."):
            try:
                resp = client.retrieve_and_generate(
                    input={"text": query},
                    retrieveAndGenerateConfiguration={
                        "type": "KNOWLEDGE_BASE",
                        "knowledgeBaseConfiguration": {
                            "knowledgeBaseId": KB_ID,
                            "modelArn": MODEL_ARN,
                            "retrievalConfiguration": {
                                "vectorSearchConfiguration": {
                                    "numberOfResults": 10
                                }
                            },
                            "generationConfiguration": {
                                "promptTemplate": {"textPromptTemplate": PROMPT_TEMPLATE},
                                "inferenceConfig": {
                                    "textInferenceConfig": {
                                        "maxTokens": 4096,
                                        "temperature": 0.2,
                                    }
                                },
                            },
                        },
                    },
                )
                answer = resp["output"]["text"]
                st.markdown(answer)

                sources = sorted(
                    {
                        ref["location"]["s3Location"]["uri"].split("/")[-1]
                        for citation in resp.get("citations", [])
                        for ref in citation.get("retrievedReferences", [])
                        if ref.get("location", {}).get("s3Location", {}).get("uri")
                    }
                )
                if sources:
                    st.caption("Források: " + ", ".join(sources))

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as e:
                st.error(f"Hiba a lekérdezés során: {e}")