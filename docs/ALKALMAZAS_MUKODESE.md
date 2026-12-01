# Az alkalmazás működése

## NVIDIA GPU használata

A `requirements.txt` CUDA 13.0-s PyTorchot telepít. Ehhez kompatibilis NVIDIA
GPU és illesztőprogram szükséges; a GPU nélküli telepítéshez másik PyTorch
csomagváltozat kell. A telepítés és ellenőrzés a projekt virtuális
környezetében Windows alatt:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Az API-t is ugyanebből a környezetből kell indítani. A beágyazó modell CUDA-ra
kerül, ha a PyTorch elérhetőnek látja; az LLM eszközét az automatikus
eszközkiosztás választja ki, ezért a tényleges GPU-használatot is ellenőrizni
kell. Induláskori előtöltésnél a modellek memóriát foglalnak.

## Alapértelmezett működés

Alapértelmezésben (`APP_MODE=simple`) a `POST /generate` a
`rule_decision`, `rule_reason` és `matched_rules` mezőket használja, az utóbbit
szövegek listájaként. A döntés és indok kötelező és nem lehet üres; a lista
elhagyható vagy üres lehet.
Példa: `{"rule_decision":"elfogadva","rule_reason":"a feltétel teljesült","matched_rules":["3.2. pont"]}`.
Opcionális a `model_name` és a `model_parameters`. A korábbi kérésmezők
(`input_data`, `message`, `facts`, `category`, `bank`, retrieval-beállítások,
`prompt_name`, `reference_answer`) továbbra is elfogadottak, de a generálás nem
használja fel őket; a prompt mindig `prompt`. Az `input_data` objektumból a
`decision`/`ruleDecision`/`rule_decision`, `reason`/`ruleReason`/`rule_reason`
és `matchedRules`/`matched_rules` mezők, illetve a `rule_result` vagy
`ruleResult` objektum ugyanilyen mezői is elfogadottak. A felső szintű mező
elsőbbséget élvez, utána az `input_data`, majd a beágyazott szabályeredmény.
Ismeretlen felső szintű mező továbbra is validációs hibát ad.
Az ASP.NET / szabálymotor adja meg a felső szintű, ügyfél számára érthető
magyar döntést és indokot, valamint az alkalmazott szabályok hivatkozásait.
A Python nem fordítja le a technikai döntéskódot és nem állapítja meg önállóan,
hogy a panasz megalapozott-e. A küldött szövegnek a tényleges szabályeredményt
kell tükröznie.
A `do_sample` minden üzemmódban ténylegesen `false`, akkor is, ha a kérés
vagy környezeti változó `true` értéket ad meg. Ilyenkor a rendszer figyelmeztetést
naplóz. A `temperature` és `top_p` mintavételezés nélkül nem kerül a modellhez;
a válasz `model_parameters` mezője a ténylegesen használt értékeket mutatja.
A `GET /models` mindkét üzemmódban kilistázza a választható modellneveket;
egyszerű módban alapértelmezés szerint ez a `qwen2.5-3b-instruct`
(`Qwen/Qwen2.5-3B-Instruct`). A modell neve és azonosítója továbbra is
beállítható a `DEFAULT_LLM_MODEL`, illetve a `QWEN2_5_MODEL_NAME` változóval.

A Hugging Face-token opcionálisan a `HF_TOKEN` környezeti változóban, vagy a
projekt gyökerében lévő `.env` fájl `HF_TOKEN` mezőjében adható meg. A
környezeti változó elsőbbséget élvez. A token a modell- és tokenizálóbetöltésekhez,
valamint az embedding- és előfeldolgozó modellekhez is továbbításra kerül;
nyilvános, hozzáférhető modellekhez nem kötelező. A `.env` fájlt ne oszd meg,
és ne kövesd Gitben.

A `prompts/prompt.txt` szabja meg a feladatot; a három mező külön, JSON-ként
kódolva kerül a promptba. A modell egyszer készíti el a levél középső részét, amelyet a szerver
fix megszólítással, bevezetővel és az `example@gmail.com` elérhetőséggel egészít
ki. Üres modellválasz vagy modellhiba esetén a végpont hibát ad, nem helyettesítő
választ. A `sources` üres. A modell természetes nyelvű kimenetének tényszerűsége
és a szabályhivatkozások teljes megjelenése nem garantálható pusztán a prompttal.

Az önálló `POST /preprocessing` végpont változatlanul elérhető: a `message`
szöveget tisztítja, anonimizálja, tényeket nyer ki és kategorizálja. Az eredmény
a klienshez kerül; az egyszerű `/generate` végpont nem futtatja automatikusan
az előfeldolgozást, és csak a megadott három szabálymezőt használja.

Az egyszerű `/generate` esetén nincs dokumentumbetöltés, embedding vagy
retrieval; egyszerű módban nincs kérésadat-fájlnaplózás. A RAG előtöltése
az egyszerű `/generate` által is használt alapértelmezett LLM-et betölti.
A modell súlyai a
szokásos Hugging Face gyorsítótárba kerülhetnek; az egyszerű `/generate`
kérésadatai nem kerülnek alkalmazásoldali tárolóba.
Az API működési naplója továbbra is rögzíthet kérésmetaadatokat és hibakódokat.

## Önálló RAG-alapú jogszabálykeresés

A `POST /generate-rag` mindkét üzemmódban külön végpont, nem módosítja a
`/generate` működését. Kötelező a nem üres `message`; opcionális a `bank`
(`OTP` vagy `Raiffeisen`, alapértelmezés `OTP`, kis- és nagybetűtől független),
`facts`, `category`, `retrieval_top_k`, `retrieval_min_similarity`, `model_name`
és `model_parameters`. Példa:

```json
{"message":"Miért vontak le átutalási díjat?","bank":"OTP","retrieval_top_k":5}
```

A végpont a kiválasztott bank indexében keres az üzenet, az esetleges tények
és kategória alapján, majd a talált dokumentumrészletek alapján az LLM-től rövid
magyar értékelést kér: jogos-e a panasz, miért, és melyik dokumentumrészlet
alapján. A prompt külön sorban kéri a pontos fizetendő díjat, ha az az
adatokból megállapítható; egyébként 0-t kér. A 0 díjmentességet is jelenthet.
Hiányos vagy ellentmondásos adatoknál a prompt további ellenőrzést kér
ahelyett, hogy kötelezően döntést hozna. A modell kimenetét és következtetését
a szerver nem ellenőrzi automatikusan; a számítás is téves lehet.
Nem igényel és nem fogad szabálymotor-döntést, és nem futtat automatikus
előfeldolgozást vagy anonimizálást: szükség esetén a kliens előbb hívja a
`/preprocessing` végpontot, és annak eredményét adja át. A válasz
`response`, `sources`, modelladatok és `prompt_version: "rag"` mezőket
tartalmaz; a `response` a modell által írt válasz, a `sources` az összes
felhasznált visszakeresett szövegrészlet. A jogszabály relevanciáját,
hatályosságát és alkalmazhatóságát nem garantálja; ezek ellenőrzést igényelnek.

Előzetesen indexelni kell a bank dokumentumait:
`python -m app.services.index_documents --bank OTP` vagy
`python -m app.services.index_documents --bank Raiffeisen`.
A `VECTOR_STORE_DIR`, `EMBEDDING_MODEL_NAME`, `RETRIEVAL_TOP_K` és
`RETRIEVAL_MIN_SIMILARITY` beállításokat ez a végpont is használja; az
embedding modellnek az indexeléskor használttal egyeznie kell.
A `RETRIEVAL_ENABLED` kapcsoló az új végpontra nem vonatkozik. Alapértelmezésben
az API induláskor előtölti és röviden bemelegíti a RAG embeddingmodelljét és
az alapértelmezett LLM-et; az API csak ezek sikeres betöltése után fogad
kéréseket. A folyamat időt és memóriát igényel, minden worker saját példányt
tölt be. A bemelegítés hibája a naplóba kerül és megakadályozza az indulást.
Kikapcsolható az indítás előtt beállított `RAG_WARMUP_ENABLED=false`
környezeti változóval; ilyenkor az egyszerű módban a modellek első használatkor
töltődnek be, legacy módban megmarad a korábbi LLM-bemelegítés. A
dokumentumkeresés csak a végpont hívásakor indul. Az előtöltés nem gyorsítja
magát a hosszú kontextuson végzett generálást.
Ha nincs megfelelő
találat, a végpont `404 RETRIEVAL_NO_SOURCES` hibát ad LLM-hívás nélkül.
Üres modellválasz esetén a válasz `503 LLM_UNAVAILABLE`.
Retrieval- vagy modellhiba esetén nem ad helyettesítő sikeres választ.
Az Uvicorn terminálnaplója jelzi a keresés és a modellhívás indulását, valamint
sikeres befejezésük időtartamát és a kérés korrelációs azonosítóját. Ez nem
mutatja a generálás közbeni előrehaladást; kikapcsolt előtöltés esetén az első
modellhívás idejébe a modell betöltése is beleszámít.
A sikeres `/generate-rag` válasz szövege a repository
`logs/rag_responses.jsonl` fájljába is bekerül, időponttal és korrelációs
azonosítóval, soronként egy JSON-objektumként. A fájl érzékeny adatokat is
tartalmazhat; csak megfelelően védett helyen, a szükséges ideig tárold. A fájl
Git által figyelmen kívül hagyott könyvtárban van. Írási hiba a terminálnaplóban
megjelenik, de az API válaszát nem változtatja meg.

## Korábbi működés (csak `APP_MODE=legacy`)

Az alábbi történeti leírás kizárólag a régi, `APP_MODE=legacy` beállítással
visszakapcsolható működésre vonatkozik. A benne szereplő „alapértelmezett”
megjelölések a legacy módon belüli beállításokat jelentik. Legacy módban a
kérés törzse fájlba is naplózódik. A mintavételezésre vonatkozó korábbi
beállítások helyett itt is a fenti, mindig kikapcsolt működés érvényes.

## Áttekintés

A Comply Flow AI Service egy FastAPI-alapú backend ügyfélüzenetek előfeldolgozására és nyelvi modellel történő válaszgenerálására. A kliensek HTTP API-n keresztül érik el; az alkalmazás nem tartalmaz felhasználói felületet vagy adatbázist.

Az alkalmazás három fő funkciót tesz elérhetővé:

- `GET /health`: egyszerű állapotjelzés.
- `POST /preprocessing`: egy üzenet tisztítása, anonimizálása, entitásainak kinyerése és kategorizálása, ha az előfeldolgozó pipeline be van állítva.
- `GET /models` és `POST /generate`: a konfigurált modellek listázása, illetve válasz generálása.

## A kérés útja

### Előfeldolgozás

A `POST /preprocessing` végpont egy `message` szöveget vár. A beállított pipeline a következő lépéseket végzi:

1. Normalizálja és megtisztítja a szöveget.
2. Regexalapú mintákkal anonimizál bizonyos személyes adatokat.
3. Entitásokat nyer ki az üzenetből, és ténylistát készít.
4. Kategóriát rendel az üzenethez.

A válaszban az átalakított `message`, a `facts` és a `category` szerepel. Ha valamelyik modellkomponens nem elérhető, a válasz `partial_success: true` értékkel és gépi `warnings` kódokkal jelzi a részleges eredményt. Üresre tisztított üzenet esetén a ténylista üres, a kategória pedig `null`.

Az alapértelmezett `app = create_app()` hívás létrehozza a `StateBuilder`-t, ezért a preprocessing route elérhető. Egyedi `create_app()` használatakor a `StateBuilder` injektálható; ha az explicit `None`, a végpont `503 PREPROCESSING_UNAVAILABLE` választ ad.

Az előfeldolgozó komponensek szerepe:

| Komponens | Mit csinál? | Használja a generálás automatikusan? |
|---|---|---|
| `MessageCleaner` | NFC Unicode-normalizálás, sortörések egységesítése, soron belüli whitespace összevonása és szélső whitespace eltávolítása. | Nem. A `StateBuilder` hívja az előfeldolgozási kérésben. |
| `MessageAnonymizer` | Regexekkel ismert e-mail-, magyar telefonszám-, IBAN-, kártyaszám-, egyes adó-/TAJ-azonosító- és névmintákat helyettesít, például `[EMAIL]` értékkel. A névminta felismeri az „a nevem Kovács Anna” és „Kovács Anna vagyok” formákat is. | Nem. Csak a preprocessing pipeline hívja. |
| `FactExtractor` | A NER-modell találatait és a megadott formátumú termék-/áradatokat címkézett tényekké alakítja; a személy-, hely- és szervezetcímkéket egységesíti. | Nem. A preprocessing válasz része, a kliensnek kell továbbadnia. |
| `NERModel` | A `NYTK/named-entity-recognition-nerkor-hubert-hungarian` magyar HuBERT modellt használja `ner` pipeline-nal és `simple` aggregálással. Lustán töltődik be. | Nem. A `FactExtractor` használja. |
| `MessageClassifier` | Egyértelmű magyar kulcsszavaknál szabályalapú besorolást végez; más esetekben a `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` zero-shot modelljét használja. A modell 0,7 alatti pontszáma esetén `OTHER` kategóriát ad. | Igen, az alapértelmezett `StateBuilder` részeként; a modell lustán, az első nem szabályalapú osztályozásnál töltődik be. |
| `StateBuilder` | A cleaner → anonymizer → extractor → classifier sorrendben futtatja a pipeline-t. A kinyerés és kategorizálás már az anonimizált szöveget kapja; modellhiba esetén részleges eredményt és figyelmeztetést ad. | Igen. A `/preprocessing` végpont használja; alapértelmezés szerint az alkalmazás létrehozza. |

Az alapértelmezett `create_app()` létrehozza és beköti a `StateBuilder`-t. A NER és a zero-shot classifier modellek az első preprocessing kéréskor töltődnek be. Ha valamelyik modell nem elérhető, a végpont a többi sikeresen végrehajtott lépés eredményét `partial_success` jelöléssel adja vissza.

A `FactExtractor` a NER `PER`, `LOC` és `ORG` címkéit rendre `PERSON`, `LOCATION` és `ORGANIZATION` kulcsokra képezi le; az entitásnevek listába kerülnek, az ismétlődő értékek kiszűrésével. Szabályalapúan ezen kívül `PRODUCT` és `PRICE` adatot is kinyer a megnevezett formátumokból. Például a „A termék amit vásároltam: ASUS TUF A16 laptop, az ára 419000 Ft.” szövegrész eredménye:

```json
{
  "PRODUCT": ["ASUS TUF A16 laptop"],
  "PRICE": ["419000 Ft"]
}
```

A termékkinyerés a `termék: ...` és `termék amit vásároltam: ...` alakokat kezeli; a találat a vesszőnél, pontosvesszőnél vagy mondatzáró pontnál ér véget. Az árkinyerés `Ft`, `HUF` vagy `forint` utótaggal megadott összegeket keres, például `419000 Ft` vagy `419 000 Ft`. Ezek célzott minták, nem általános termék- vagy pénzügyi adatfelismerők; jelöletlen terméknevet, pénznem nélküli számot vagy más mondatszerkezetet kihagyhatnak.

A gyorsítótárban lévő magyar modell offline, szintetikus „Kovács Anna ... Budapesten ... Magyar Postánál” tesztmondaton `PER: Kovács Anna`, `LOC: Budapesten` és `ORG: Magyar Post` találatot adott. A szervezetnév végéről az „-ánál” rag lemaradt, tehát az entitáshatárok nem minden esetben pontosak. A pipeline előbb anonimizál: ha egy nevet az anonimizáló felismer, a NER már a `[NAME]` helyettesítőt kapja, nem az eredeti nevet. Ez adatvédelmi szempontból szándékos, így az adott személynév nem kerül a `facts` mezőbe. A modell pontossága nincs átfogó magyar tesztkészleten mérve.

A besoroláshoz nem szükséges saját tanítóadat vagy külön tanítási folyamat: az alkalmazás előre betanított többnyelvű NLI-modellt használ, saját szabályokkal kiegészítve. A pénzügyi kategóriák a `TRANSACTION_TAX`, `SAVINGS_ACCOUNT_INTEREST`, `SAVINGS_ACCOUNT_TERMS`, `BANK_TRANSFER_FEES`, `SAVINGS_ACCOUNT_FEES` és az általános `BANKING`. A specifikus szabályok — például az átutalási díj és tranzakciós illeték — az általános banki szabály előtt futnak; a megtakarítási számla/Persely kamata, feltételei és díjai külön kategóriát kapnak. A meglévő általános ügyfélpanasz-kategóriák megmaradtak. Egyértelmű kulcsszótalálat hiányában a zero-shot modell pontszámai közül az első címkét csak legalább 0,7-es értéknél fogadja el, egyébként `OTHER` az eredmény. A .NET rule engine kategóriakészletével a teljes kimeneti lista külön össze kell hangolni, mert a Python a korábbi kategóriákat is visszaadhatja.

A modell futásidejű függőség marad a szabályokkal nem lefedett üzenetekhez: első ilyen besoroláskor a `transformers` könyvtárnak és a `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` modell letöltött vagy cache-elt súlyainak elérhetőnek kell lenniük. A modell neve a `ZERO_SHOT_CLASSIFIER_MODEL` változóval állítható. Ha a modell nem tölthető be, a `StateBuilder` `CLASSIFICATION_UNAVAILABLE` figyelmeztetést ad, kivéve ha a kérésre egy szabály már besorolást adott.

A 0,7-es küszöb működési alapérték, nem magyar tesztkészleten kalibrált mérési eredmény. A szabályok és a modell magyar panaszokra adott pontossága nincs reprezentatív, címkézett adatkészleten validálva; éles használat előtt ilyen készleten kell mérni.

### Válaszgenerálás

A `POST /generate` kétféle bemenetet fogad:

- `message`: az API automatikusan lefuttatja rajta a teljes előfeldolgozási láncot (tisztítás, anonimizálás, ténykinyerés és besorolás), és az eredményt használja a prompt kitöltéséhez. Nem indul generálás `OTHER`/üres tényértékekkel pusztán azért, mert a kliens nem futtatta le előre a `/preprocessing` végpontot.
- `input_data`: teljes promptkontextus, közvetlenül a promptváltozók kitöltésére. Ezt olyan kliens használhatja, amely már előfeldolgozta az üzenetet; minden kiválasztott promptváltozót meg kell adnia.

Legalább az egyik bemeneti mód szükséges. Ha csak `message` szerepel, a szerver automatikusan előfeldolgozza. Ha `input_data` és `message` is érkezik, a `message` már előfeldolgozott szövegnek számít, és az `input_data`-ból normalizált üzleti kontextussal együtt kerül a promptba; ebben az esetben a szerver nem futtat újabb előfeldolgozást. Ha egyik bemeneti mód sincs megadva, `400 GENERATION_INPUT_INVALID` érkezik. Automatikus előfeldolgozás sikertelensége `503 PREPROCESSING_UNAVAILABLE` vagy `504 PREPROCESSING_TIMEOUT`, részleges eredménye `503 PREPROCESSING_INCOMPLETE`; az ismeretlen felső szintű mező `422 VALIDATION_ERROR`, a nem támogatott modellparaméter `400 MODEL_PARAMETERS_INVALID` választ ad.

A promptverzió azonosítója a promptfájl kiterjesztés nélküli neve: `prompt_name: "v1.1"` pontosan a `v1.1.txt` fájlt választja ki a `PROMPT_DIR` könyvtárból. Ha a kérés nem ad meg verziót, a `DEFAULT_PROMPT_NAME` (alapértékben `v1.1`) érvényesül. A válasz `prompt_version` mezője a kiválasztott azonosítót adja vissza. Ismeretlen verzió `404 PROMPT_VERSION_NOT_FOUND` hibát eredményez.

`message` önmagában a szerveroldali előfeldolgozási folyamatot indítja el. `input_data` mellett a `message` a `customerMessage` és `cleanedText` értékét adja. Az új .NET-kérés leképezése: `input_data.case_state.category` → `caseType` (a felső szintű `category` elsőbbségével); felső szintű `facts` → `structuredCaseState`; `input_data.decision` → `ruleDecision` (ha hiányzik, `input_data.rule_result.decision`); `input_data.reason` → `ruleReason`. A `case_state` és `rule_result` eredeti alakjában is megmarad. A felső szintű `bank`, ennek hiányában az `input_data.bank` választja a retrieval készletét; a bankérték `OTP` vagy `Raiffeisen`, kis-/nagybetűtől függetlenül, alapértéke `OTP`. Egymásnak ellentmondó felső és belső bankérték `422 VALIDATION_ERROR` hibát ad. A Python API nem futtat szabálymotort. A válasz magyar, udvarias hangnemét maga a prompt írja elő.

Az új .NET DTO példája kompatibilis a `/generate` végponttal, beleértve a `snake_case` `case_state` és `rule_result` mezőket, az `input_data.bank: "otp"` értéket, valamint a felső szintű előfeldolgozott `message`, `facts` és `category` mezőket. A régebbi, már normalizált promptkontextust küldő kliensek továbbra is használhatják a `customerMessage`, `caseType`, `structuredCaseState`, `ruleDecision` és `ruleReason` mezőket. A `retrievedContext` mezőt a szerver állítja elő a visszakeresett szövegrészletekből. A modell kimenetét a rendszer visszautasítja, ha belső promptcímkéket, JSON-/ténykinyerési eredményt vagy Markdown-táblázatot ad vissza; tájékoztatási döntés mellett sem adhat ki jogos/jogtalan következtetést. Hibás válasz esetén egyszer javítást kér; ha az sem megfelelő, figyelmeztetést naplóz és semleges fallback választ ad. A repository nem tartalmaz ASP.NET-forráskódot, ezért annak DTO-leképezését itt nem lehet ellenőrizni.

A `v1.1` prompt a részletes `rule_result` / `ruleResult` objektumot is megkapja, és a panasz lényeges adataira, valamint az alátámasztott feltételekre építő választ kér. A szabályeredmény és az ügyfél állítása nem helyettesíti a ténylegesen visszakeresett hirdetményszöveget. A kimeneti ellenőrzés a belső döntésazonosítókat és a bemenetben, szabályeredményben vagy visszakeresett szövegben nem szereplő százalékértékeket is kiszűri; ez nem garantálja az állítások helyességét vagy a válasz nyelvi minőségét.

A feldolgozás menete:

1. A rendszer kiválasztja a kért promptot, vagy a `v1.1` alapértelmezett promptot.
2. A prompt `{{kulcs}}` alakú változóit behelyettesíti a bemeneti adatokból. Hiányzó kulcs esetén hiba keletkezik; a lista- és objektumértékek JSON-ként kerülnek a promptba. A visszakeresett dokumentumkontextus külön, egyszerű szövegként kerül beillesztésre, belső azonosítók és JSON-boríték nélkül.
3. Kiválasztja a kért modellt, vagy az alapértelmezettet.
4. A `ClaimValid`/`ClaimInvalid` döntést pozitív/negatív válaszirányként adja át a modellnek; a `BankTransferFeesGuidance` csak tájékoztatási útvonal. Nem értékelt vagy ismeretlen döntésnél, illetve döntés nélküli `OTHER` kategóriánál semleges ügyfélválaszt ad LLM-hívás nélkül. Egyéb esetben meghívja a Hugging Face-alapú modellt. Ha a modell üres, belső formátumú, az ügyfél teljes üzenetét visszamondó, döntéssel ellentétes vagy hiányos választ ad, a szolgáltatás egyszer javítást kér, majd sikertelenség esetén naplóz és fallback választ ad `200` státusszal.
5. Ha a kérés `reference_answer` mezőt is tartalmaz, a rendszer kiszámítja a generált válasz token-szintű F1-egyezését a referencia-válasszal.

A `reference_answer` opcionális, nem kerül be a modell promptjába. Megadásakor a válasz `reference_similarity` mezője 0 és 1 közötti token-F1 pontszámot tartalmaz (1 = teljes tokenegyezés), a `reference_similarity_metric` pedig `token_f1`. A mérés kis-/nagybetűtől független, Unicode-normalizált szótokeneket és ismétlődő szavakat is figyelembe vesz. Ez lexikai egyezés, nem szemantikai vagy tényszerű pontosság: parafrázisnál alacsony lehet, azonos szavak mellett pedig nem igazolja a tények helyességét. Referencia nélkül mindkét mező `null`.

A sikeres válasz a `GenerationResponse` sémát követi: a `success` mindig `true`, a `response` nem üres ügyfélnek szánt szöveg, a `model_parameters` a ténylegesen alkalmazott értékeket tartalmazza, a `model_id` helyi vagy nem publikálható modellútvonal esetén `null`. LLM-hívás nélküli semleges válasznál a `model_name` és `model_id` `null`, a `model_parameters` üres objektum. A generált belső prompttartalom vagy hibás válasz nem ügyfélnek szánt fallback szöveggel, hanem `200` válasszal zárul. `503 LLM_UNAVAILABLE` tényleges LLM-futtatási hiba esetén érkezik. Ezek a kimeneti ellenőrzések nem igazolják a természetes nyelvű válasz ténybeli helyességét. A referencia-pontszám és a metrikaneve vagy egyszerre szerepel, vagy mindkettő `null`. A kérés és válasz sémáját az OpenAPI `GenerationRequest` és `GenerationResponse` komponensei is leírják.

A felelősségi határ különálló: a `GenerationService` választ promptot, behelyettesíti a bemeneteket, kiválasztja a kért vagy alapértelmezett modell konfigurációját, majd összeállítja a generálási eredményt. Az `LLMService` ellenőrzi a modellválasztást és a paramétereket, majd továbbítja a kérést a `QwenModel` adapternek. Az adapter a nyilvános Hugging Face modellazonosítóról tölti le a modellt és a tokenizálót, chat prompttá alakítja az üzenetet, és meghívja a Transformers `model.generate` metódusát. Ehhez nem kell `HF_TOKEN`; internetkapcsolat és helyi futtatási erőforrás szükséges.

A modell a `DEFAULT_LLM_MODEL` beállítással választható ki alapértelmezettként, kérésenként pedig a `model_name` mezővel írható felül. A generálási alapértékek globálisan `LLM_MAX_NEW_TOKENS`, `LLM_DO_SAMPLE`, `LLM_TEMPERATURE`, `LLM_TOP_P`, modellenként pedig a modellprefixszel ellátott megfelelő környezeti változókkal módosíthatók. A kérés `model_parameters` mezője egy adott generálásra írhatja felül az értékeket. A válasz a ténylegesen használt modellazonosítót és paramétereket adja vissza.

A modellt és a tokenizálót a Hugging Face-ről tölti le, és az alkalmazás induláskori bemelegítése tölti be. Ezért az első indítás hosszabb ideig tarthat; a letöltéshez internetkapcsolat, a futtatáshoz pedig megfelelő helyi erőforrás szükséges.

### API-válaszok és hibák

A sikeres `/preprocessing` válasz minden esetben az `app.schemas.preprocessing.PreprocessingResponse` Pydantic-modell szerinti JSON. A séma mezői: `success` (mindig `true`), anonimizált `message`, `facts` (sztringkulcsokhoz tartozó sztringlisták), a kategórialista egyik eleme vagy `null`, `partial_success`, valamint a gépi `warnings` kódok és a hozzájuk tartozó `warning_details`. A `partial_success` pontosan akkor `true`, ha legalább egy figyelmeztetés szerepel; minden figyelmeztetéshez pontosan egy részlet tartozik. Modellhiba esetén a többi sikeresen végrehajtott eredmény megmarad. A `warning_details` kizárólag kivételtípusokat tartalmaz, nem kivételüzenetet vagy fájlútvonalat. Üres bemenetnél ugyanez a válaszséma érvényes, üres `message` és `facts`, `null` kategória, valamint üres figyelmeztetéslisták mellett. Az OpenAPI `PreprocessingResponse` sémája ugyanezt a szerződést írja le. A `/models` válasz ugyanígy sikerjelzőt tartalmaz. A `/generate` válasz mezői:

```json
{
  "success": true,
  "response": "A modell által előállított szöveg",
  "prompt_version": "v1.1",
  "model_name": "qwen2.5-0.5b-instruct",
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
  "model_parameters": {
    "max_new_tokens": 512,
    "do_sample": false
  },
  "reference_similarity": 0.8,
  "reference_similarity_metric": "token_f1",
  "sources": [
    {
      "source_id": "OTP-HIRDETMÉNY.txt#chunk-3",
      "document_name": "OTP-HIRDETMÉNY.txt",
      "chunk_index": 3,
      "text": "A visszakeresett dokumentumrészlet.",
      "start_char": 240,
      "end_char": 286,
      "similarity": 0.91
    }
  ]
}
```

Példa referencia-választ tartalmazó kérésre: `{"message":"Hol van a rendelésem?","reference_answer":"A rendelését hamarosan kézbesítjük."}`.

Hiba esetén nincs HTTP 200-as sikernek álcázott válasz. A hibaséma:

```json
{
  "success": false,
  "error": {
    "code": "PROMPT_VERSION_NOT_FOUND",
    "message": "The requested prompt version was not found.",
    "correlation_id": "..."
  }
}
```

A kérés `X-Correlation-ID` fejlécét a szerver csak biztonságos karakterekkel és legfeljebb 128 karakterrel fogadja el; más esetben új azonosítót generál. Az azonosítót válaszfejlécben is visszaadja. A naplózás útvonalat, metódust, státuszt, korrelációs azonosítót és szükség esetén kivételtípust rögzít, de nem naplózza a kérés vagy válasz törzsét.

| Eset | HTTP-státusz | Hibakód |
|---|---:|---|
| Hibás JSON vagy mezővalidáció | `422` | `VALIDATION_ERROR` |
| Hiányzó generálási bemenet vagy érvénytelen promptadat | `400` | `GENERATION_INPUT_INVALID` |
| Nem teljes automatikus előfeldolgozási eredmény | `503` | `PREPROCESSING_INCOMPLETE` |
| Nem támogatott modell vagy modellparaméter | `400` | `MODEL_NOT_SUPPORTED` / `MODEL_PARAMETERS_INVALID` |
| Nem található promptverzió | `404` | `PROMPT_VERSION_NOT_FOUND` |
| Modell, prompt vagy preprocessing függőség nem érhető el | `503` | végponttól függő `*_UNAVAILABLE` |
| A modell, retrieval vagy pipeline ténylegesen `TimeoutError` kivételt jelez | `504` | `GENERATION_TIMEOUT` / `RETRIEVAL_TIMEOUT` / `PREPROCESSING_TIMEOUT` |
| Nem várt belső hiba | `500` | `INTERNAL_SERVER_ERROR` |

Az alkalmazás alapértelmezés szerint a repository `prompts` könyvtárából tölti be a promptokat, így külön `PROMPT_DIR` beállítás nélkül is elindul a generálási szolgáltatás. Egyedi könyvtár a `PROMPT_DIR` változóval adható meg. Ha a könyvtár vagy az alapértelmezett prompt nem érhető el, az alkalmazás naplózza a konfigurációs hibát, elindul, a `/generate` pedig strukturált `503` választ ad. A `/health` továbbra is egyszerű folyamat-állapotjelzés.

Az OTP szabályfájlok: `OTP-Uzletszabalyzat.txt`, `2012. évi CXVI. törvény a pénzügyi.txt` és `OTP-HIRDETMÉNY.txt`; a Raiffeisen fájljai: `2012. évi CXVI. törvény a pénzügyi.txt`, `HIRDETENY-Raiffeisen.txt` és `Lakossagi-uzletszabalyzat-Raiffeisen.txt`. Alapértelmezett mappájuk rendre `C:\Users\<felhasználó>\OTP` és `C:\Users\<felhasználó>\Raiffeisen`. Mappák külön állíthatók az `OTP_RULES_DIR` és `RAIFFEISEN_RULES_DIR` változókkal; a korábbi `REFERENCE_DOCUMENTS_DIR` beállítás továbbra is az OTP mappára vonatkozik. A szövegek UTF-8, BOM-os UTF-8, BOM-os UTF-16 és magyar Windows-1250 kódolással olvashatók. A `DocumentChunker` legfeljebb 400 tokenes, 60 tokenes átfedésű darabokat készít az embeddingmodell tokenizálójával (alapértelmezésben `EMBEDDING_MODEL_NAME`), mondat- és bekezdéshatárokra igazítva; így a darabok nem lépik át a modell 512 tokenes határát, és nem csonkulnak indexeléskor. A tokenizáló első használatkor töltődik be. A forrásfájlok indexelése külön futtatandó: `python -m app.services.index_documents --bank OTP` vagy `python -m app.services.index_documents --bank Raiffeisen`; egy futás csak a kiválasztott bank fájljait olvassa be és indexeli. A `/generate` kérés `bank` mezője (`OTP` vagy `Raiffeisen`, alapértelmezése `OTP`) kizárólag a megfelelő bank vektorindexéből kér vissza dokumentumrészleteket. Az OTP index a `VECTOR_STORE_DIR` gyökérben, a Raiffeisen index annak `raiffeisen` alkönyvtárában tárolódik. A retrieval engedélyezéséhez `RETRIEVAL_ENABLED=true` szükséges.

Az embedding modell a `intfloat/multilingual-e5-small`; a dokumentumrészletek `passage: `, a keresési kérdések `query: ` prefixet kapnak, majd az embeddingek attention-mask szerinti mean pooling és L2-normalizálás után kerülnek a ChromaDB-be. Az `EmbeddingService` lustán tölti be a modellt. A `VECTOR_STORE_DIR` gyökérkönyvtárban az OTP index tárolódik, a Raiffeisen index pedig annak `raiffeisen` alkönyvtárában. Az indexelő parancs bankonként fut: `python -m app.services.index_documents --bank OTP` vagy `python -m app.services.index_documents --bank Raiffeisen`; minden futás csak a kiválasztott bank fájljait olvassa és indexeli. A fájlmappákat az `OTP_RULES_DIR` és `RAIFFEISEN_RULES_DIR` (régi OTP-beállításként a `REFERENCE_DOCUMENTS_DIR`), a vektortár gyökerét a `VECTOR_STORE_DIR`, az embedding modellt az `EMBEDDING_MODEL_NAME` adja meg. Indexelés nem fut automatikusan az API indulásakor vagy az ügyfélüzenet feldolgozásakor.

Egy kérés kizárólag a `bank` mező által kiválasztott bank indexében keres, az OTP és Raiffeisen források nem kerülnek közös találati listába. Az alapértelmezett találatszám 5 (`RETRIEVAL_TOP_K`), a minimális hasonlóság 0,7 (`RETRIEVAL_MIN_SIMILARITY`), amelyek kérésenként felülírhatók. A keresés a tisztított/anonimizált ügyfélüzenet, az előfeldolgozott kategória és tények, valamint az elérhető szabályeredmény alapján építi össze a lekérdezést. A találatok a `retrievedContext` promptváltozóba és a válasz `sources` mezőjébe kerülnek.

## API-példák

Egyszerű generálási kérés:

```json
{
  "message": "Szeretném megtudni, hogyan kezelik a személyes adataimat.",
  "facts": {
    "language": ["hu"]
  },
  "category": "GENERAL_COMPLAINT",
  "prompt_name": "v1.1",
  "model_name": "qwen2.5-0.5b-instruct"
}
```

Az opcionális `prompt_name` és `model_name` elhagyható; ilyenkor az alapértelmezett értékek érvényesülnek. A válasz például:

```json
{
  "success": true,
  "response": "A modell által előállított szöveg",
  "prompt_version": "v1.1",
  "model_name": "qwen2.5-0.5b-instruct",
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
  "model_parameters": {
    "max_new_tokens": 512,
    "do_sample": false
  }
}
```

Elérhető modellek lekérése:

```http
GET /models
```

Egészségjelzés lekérése:

```http
GET /health
```

A `/health` csak azt jelzi, hogy az alkalmazás válaszol; nem ellenőrzi a modell vagy az előfeldolgozó működőképességét. Az API pontos sémái és a hibaválaszok a FastAPI OpenAPI dokumentációjában is megtekinthetők.

## Indítás és konfiguráció

A függőségeket és az alkalmazást ugyanazzal a projekt virtuális környezettel használd. Ha a `.venv` még nem létezik, egyszer hozd létre, majd telepítsd bele a csomagokat:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

A fejlesztői szerver indítása PowerShellből:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Ne indítsd az alkalmazást egy másik, globális `python` interpreterrel: annak külön csomagkörnyezete van, és hiányozhat belőle például a `transformers`, ami a NER és a zero-shot kategorizáló betöltéséhez szükséges.

Az alkalmazás minden HTTP-kérést naplóz a repository `logs/requests.jsonl` fájljába, JSONL formátumban. A napló tartalmazza a teljes kérés törzsét, a végpontot, az időpontot, a válasz státuszkódját és a korrelációs azonosítót. Egyedi fájlútvonal a `REQUEST_LOG_FILE` környezeti változóval adható meg; relatív útvonal esetén a repository gyökérkönyvtárához képest értendő. A kérés törzse személyes vagy bizalmas adatot tartalmazhat, ezért ezt a naplófájlt csak tesztadatokkal használd, ne oszd meg, és töröld, ha már nincs rá szükség.

A promptkönyvtár alapértelmezett helye a repository `prompts` könyvtára, és tartalmazza a `v1.1.txt` fájlt. Egyedi promptkészlet használatához állítsd be a `PROMPT_DIR` változót, például `$env:PROMPT_DIR = "C:\utvonal\a\promptokhoz"`. A könyvtárnak léteznie kell, és legalább egy nem üres `.txt` fájlt kell tartalmaznia. A fájlnév kiterjesztés nélküli része a prompt azonosítója; például a `v1.1.txt` azonosítója `v1.1`. Az alkalmazás induláskor beolvassa a promptokat, és ellenőrzi az alapértelmezett prompt meglétét. A hiányzó vagy nem olvasható konfiguráció naplóbejegyzést és a generálási végponton `503` választ eredményez; a `/health` ettől még válaszol.

A generálás alapértelmezett promptazonosítója a `DEFAULT_PROMPT_NAME` változóval állítható be; alapértéke `v1.1`. Az API-kérés `prompt_name` mezője ezt felülírhatja. Az induláskor a szolgáltatás ellenőrzi, hogy az alapértelmezett prompt megtalálható-e a betöltött promptok között.

Az egyetlen regisztrált modell az alapértelmezett `qwen2.5-0.5b-instruct`. A Hugging Face modellazonosító a `QWEN2_5_MODEL_NAME` változóval, ennek hiányában a `QWEN_MODEL_NAME` változóval konfigurálható.

A `GET /models` az egyetlen regisztrált Qwen modellt sorolja fel; a letöltött fájlok meglétét nem ellenőrzi. A `model_name` elhagyása az alapértelmezett modellt választja; a szerver nem helyettesíti automatikusan a kifejezetten kért modellt. A nyilvános modell letöltéséhez nem kell Hugging Face token, de a letöltési hiba vagy a helyi erőforrások hiánya `503 LLM_UNAVAILABLE` hibát okozhat.

A generálási beállítások alapértékei: `LLM_MAX_NEW_TOKENS` (`512`), `LLM_DO_SAMPLE` (`false`), `LLM_TEMPERATURE` (`1.0`) és `LLM_TOP_P` (`1.0`). Ezek a `QWEN2_5_*` változókkal írhatók felül; a változónév végződése `MAX_NEW_TOKENS`, `DO_SAMPLE`, `TEMPERATURE` vagy `TOP_P`. A zero-shot classifier modellazonosítója a `ZERO_SHOT_CLASSIFIER_MODEL` változóval cserélhető, alapértéke `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`. A kérés opcionális `model_parameters` objektuma egy-egy generálásra írhatja felül az LLM beállításait. A pozitív `max_new_tokens`, pozitív és véges `temperature`, valamint a `(0, 1]` tartományú `top_p` kötelező. A mintavételezés mindig kikapcsolt; a `temperature` és `top_p` ezért nem kerül a modellhívásba. A sikeres válasz csak a ténylegesen alkalmazott paramétereket tartalmazza.

A HTTP-kérések alkalmazásszintű timeoutja 600 másodperc. A Transformers modellbetöltése és inferenciája helyi, szinkron művelet; az alkalmazás timeoutja nem szakítja meg megbízhatóan a CPU/GPU-n futó inference-t. A függőség tényleges `TimeoutError` kivétele külön is `504` választ eredményezhet, és egy külső gateway ennél rövidebb timeoutot is alkalmazhat, miközben a szerver még dolgozik. Az API `504` válasza nem állítja le a szervert; szerverleállításkor vagy más feladatmegszakításkor az ASGI-kérés `CancelledError`-t kaphat, amelyet az alkalmazás nem alakít át hamis `500` válasszá. A naplóban `api_request_cancelled` jelenik meg, a JSONL-ben pedig `cancelled: true`, a már elküldött státusz hiányában `status_code: null` és a rendelkezésre álló korrelációs azonosító. A megszakítás továbbterjed az ASGI-szerverhez, amely leállításkor továbbra is kiírhat tracebacket; ez nem állítja le a már futó szinkron modellműveletet. Szabályos leállításhoz a futó kéréseket hagyni kell befejeződni; az ismételt megszakító jelzés ezt meghiúsíthatja. A modellletöltéshez és futtatáshoz megfelelő hálózati hozzáférés és számítási erőforrás szükséges lehet.

**Szabálykészlet:** jelenleg nincs implementált Rule Engine vagy verziózott szabálykészlet-betöltés. A `message` alapú kérés fix `provide_information` értéket, indoklást és üres `matchedRules` listát állít elő; ez nem szabályfuttatás. Valódi ruleset-verzió alkalmazásához szükség van a szabálykészlet formátumára, a döntési szabályokra és a kívánt verziók meghatározására.

## Korlátok

- Az anonimizálás meghatározott mintákra épül; nem ismer fel minden személyes adatot, és önmagában nem jelent adatvédelmi garanciát.
- A NER és zero-shot modellek első használatakor Hugging Face letöltést vagy cache-hozzáférést igényelnek; ezek kiesése részleges eredményt okoz.
- A zero-shot kategóriabesorolás magyar panaszokon elért pontossága nincs mérve vagy elfogadási küszöbhöz kötve.
- Nincs hitelesítés, jogosultságkezelés, sebességkorlátozás vagy adatbázis.
- A válasz minősége nem garantált; a modell determinisztikus beállítással legfeljebb 512 új tokent generál.
- A `504` nem szerveroldali inference-megszakítás: a jelenlegi lokális modellfuttatásnak nincs külön beállított időkerete.

Részletes követelményekért, API-hibákért és a konfiguráció teljes modell-listájáért lásd a [Szoftverkövetelmény-specifikációt](SRS.md).
