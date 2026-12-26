import json
import shutil
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner

from bluesky_socialvec import (AccountNotFoundError, InvalidAccountError, ModelNotFoundError,
                               SocialVec, SocialVecError, bluesky)
from bluesky_socialvec.api import create_app
from bluesky_socialvec.cli import main


@pytest.fixture
def sv(home):
    return SocialVec()


def test_models_are_found_by_latest_name_and_path(home, model_dir):
    assert SocialVec().model_name == SocialVec("tiny").model_name == SocialVec(model_dir).model_name == "tiny"
    with pytest.raises(ModelNotFoundError, match="Train one"):
        SocialVec("other")


@pytest.mark.parametrize("account", ["did:plc:cat", "cat.bsky.social", "@CAT.bsky.social", "cat"])
def test_ways_to_name_an_account(sv, account):
    assert sv[account].tolist() == [4, 0, 0]
    assert account in sv
    assert sv.get_userid(account) == "did:plc:cat"
    assert sv.get_handle(account) == "cat.bsky.social"


def test_unknown_and_invalid_accounts(sv):
    for unknown in ("nobody", "did:plc:nobody", "handle.invalid"):
        assert unknown not in sv
        with pytest.raises(AccountNotFoundError, match="not in SocialVec model tiny"):
            sv[unknown]
    for invalid in (12, None, "", "@"):
        with pytest.raises(InvalidAccountError):
            sv[invalid]


def test_changing_a_result_leaves_the_model_alone(sv):
    sv["cat"][:] = 9
    assert sv["cat"].tolist() == [4, 0, 0]


def test_similar(sv):
    result = sv.get_similar("cat", topn=2)
    assert result["handle"].iat[0] == "Kitten.example.com"
    assert result["similarity"].is_monotonic_decreasing and "did:plc:cat" not in set(result["did"])
    assert set(sv.get_similar(["cat", "dog"], 2)["name"]) == {"Kitten", "Puppy"}
    assert sv.get_similar(sv["cat"], 1)["name"].tolist() == ["Cat"]  # a vector has no name to leave out
    assert len(sv.get_similar("cat", 100)) == 4
    assert len(sv.get_similar("cat", 100, min_followers=40)) == 2
    assert len(sv.get_similar("cat", 0)) == 0
    with pytest.raises(InvalidAccountError):
        sv.get_similar([])
    with pytest.raises(InvalidAccountError):
        sv.get_similar(np.zeros(5))


def test_similarity(sv):
    assert sv.get_similarity("cat", "cat") == pytest.approx(1)
    assert sv.get_similarity("cat", "dog") == pytest.approx(0)
    assert sv.get_similarity("cat", sv["cat"] * 5) == pytest.approx(1)


def test_orientation(sv):
    assert sv.get_orientation("kitten.example.com", "cat", "dog") > 0.5
    assert sv.get_orientation("puppy", "cat", "dog") < -0.5


def test_average(sv):
    vector, count = sv.get_average_embeddings(["cat", "dog", "nobody", 5])
    assert count == 2 and vector.tolist() == [2, 1, 0]
    vector, count = sv.get_average_embeddings([])
    assert count == 0 and not vector.any()
    with pytest.raises(InvalidAccountError):
        sv.get_average_embeddings("cat")


def test_user_embedding_follows_every_page(sv, monkeypatch):
    pages = {"": {"follows": [{"did": "did:plc:cat"}], "cursor": "x"},
             "x": {"follows": [{"did": "did:plc:dog"}, {"did": "did:plc:stranger"}]}}
    monkeypatch.setattr(bluesky, "call", lambda method, params: pages[dict(params).get("cursor", "")])
    assert sv.get_user_embedding("@someone.bsky.social")[1] == 2


def test_classifier(sv, home):
    rng = np.random.default_rng(0)
    vectors = [sv[a] + rng.normal(0, 0.05, 3) for a in ("cat", "dog") for _ in range(10)]
    sv.classifier.train("pet", vectors, ["cat"] * 10 + ["dog"] * 10)
    again = SocialVec()  # it is stored with the model
    assert again.classifier.classifier_names == ["pet"]
    label, confidence = again.classifier.predict("pet", sv["puppy"])
    assert label == "dog" and 0 < confidence <= 1
    assert sum(again.classifier.predict_proba("pet", sv["cat"]).values()) == pytest.approx(1)
    with pytest.raises(SocialVecError, match="available: pet"):
        sv.classifier.predict("other", sv["cat"])
    with pytest.raises(SocialVecError, match="two classes"):
        sv.classifier.train("bad", vectors, ["x"] * 20)


def test_command_line(home, tmp_path, monkeypatch):
    def run(*args):
        return CliRunner().invoke(main, args)

    assert "Kitten" in run("similar", "cat", "-n", "1").output
    assert run("similarity", "cat", "dog").output.strip() == "0.0000"
    assert "puppy.bsky.social" in run("search", "pupp").output
    assert "tiny" in run("info").output
    monkeypatch.setattr(bluesky, "get_follows", lambda user: ["did:plc:cat"])
    online = run("user", "someone.bsky.social", "--min-followers", "60").output
    assert "Based on 1 followed" in online and "Cat" in online and "Kitten" not in online
    failed = run("similar", "nobody")
    assert failed.exit_code == 1 and "Error: nobody is not in" in failed.output

    labels = tmp_path / "labels.csv"
    labels.write_text("account,label\n" + "cat,feline\nkitten.example.com,feline\n" * 3
                      + "dog,canine\npuppy,canine\n" * 3 + "nobody,canine\n")
    trained = run("train-classifier", "pet", str(labels), "--entities")
    assert trained.exit_code == 0 and "on 12 accounts" in trained.output
    assert run("predict", "pet", "dog").output.startswith("canine")


def test_http_api(sv):
    client = create_app(sv).test_client()
    assert client.get("/info").json["accounts"] == 5
    assert client.get("/get_userid?handle=cat").json == {"userid": "did:plc:cat"}
    assert client.get("/get_similar?input=cat&topn=1").json[0]["name"] == "Kitten"
    assert client.get("/get_similarity?entity1=cat&entity2=cat").json["similarity"] == pytest.approx(1)
    assert client.get("/get_embeddings?entity=cat").json == {"embeddings": [4, 0, 0]}
    assert client.post("/get_average_embeddings", json={"entity_list": ["cat", "x"]}).json["count"] == 1
    assert client.get("/get_embeddings?entity=nobody").status_code == 404
    for bad in ("/get_embeddings", "/get_similar?input=cat&topn=many"):
        assert client.get(bad).status_code == 400
    assert client.post("/predict", json=[]).status_code == 400


def test_explorer(sv, monkeypatch):
    client = create_app(sv).test_client()
    assert b"SocialVec explorer" in client.get("/").data
    # bsky.app fails on profile addresses whose colons are escaped (did%3Aplc%3A...).
    assert b"https://bsky.app/profile/${a.did}`" in client.get("/").data
    assert [a["name"] for a in client.get("/search?text=@PUP").json] == ["Puppy"]
    assert [a["key"] for a in client.get("/search?text=&topn=5").json] == [
        "cat.bsky.social", "Kitten.example.com", "dog.bsky.social", "puppy.bsky.social", "did:plc:gone"]

    one = client.get("/explore?account=cat&topn=3").json
    assert one["picked"][0]["name"] == "Cat" and one["similar"][0]["name"] == "Kitten"
    assert sorted(a["position"] for a in one["similar"]) == [0, 1, 2]
    two = client.get("/explore?account=cat&account=dog").json
    assert {a["name"] for a in two["similar"][:2]} == {"Kitten", "Puppy"}
    assert np.allclose(two["matrix"], np.eye(2))
    for topn in (1, 2):
        assert len(client.get(f"/explore?account=cat&topn={topn}").json["similar"]) == topn
    assert client.get("/explore?account=cat&min_followers=1000").json["similar"] == []

    monkeypatch.setattr(bluesky, "get_follows", lambda user: ["did:plc:cat"] if user == "fan.example" else [])
    fan = client.get("/explore?account=follows:fan.example").json
    assert fan["picked"][0]["based_on"] == 1 and fan["similar"][0]["name"] == "Cat"
    assert client.get("/explore?account=follows:loner.example").status_code == 400
    assert client.get("/explore?account=nobody").status_code == 404
    for bad in ("/explore", "/explore?account=cat&min_followers=x", "/explore?" + "account=cat&" * 21):
        assert client.get(bad).status_code == 400


def test_search_puts_an_exact_handle_first(sv):
    sv.entities.loc[0, "name"] = "Friend of puppy"
    names = [a["name"] for a in create_app(sv).test_client().get("/search?text=puppy").json]
    assert names == ["Puppy", "Friend of puppy"]


ASK_WEBSITE = """
const fs = require("fs"), zlib = require("zlib"), dir = process.argv[1];
const {createModel} = require(dir + "/web_model.js");
const site = JSON.parse(/WEBSITE = (.*);<\\/script>/.exec(fs.readFileSync(dir + "/index.html", "utf8"))[1]);
const [table, vectors] = site.files.map(f => zlib.gunzipSync(fs.readFileSync(dir + "/" + f)));
const buffer = vectors.buffer.slice(vectors.byteOffset, vectors.byteOffset + vectors.length);
const ask = createModel(site.info, table.toString(), buffer, async () => ["did:plc:cat", "did:plc:dog", "did:plc:other"]);
(async () => {
  const answers = [];
  for (const url of JSON.parse(process.argv[2])) {
    const [path, query] = url.split("?");
    answers.push(await ask(path, query).catch(e => ({error: e.message})));
  }
  console.log(JSON.stringify(answers));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_website_answers_like_the_server(sv, tmp_path, monkeypatch):
    site = tmp_path / "site"
    for _ in range(2):  # exporting again replaces the old data
        assert CliRunner().invoke(main, ["export-web", str(site)]).exit_code == 0
    assert len(list(site.glob("*.bin"))) == 2
    monkeypatch.setattr(bluesky, "get_follows", lambda user: ["did:plc:cat", "did:plc:dog", "did:plc:other"])
    urls = ["search?text=@PUP", "search?text=cat", "search?text=&topn=5", "explore?account=cat&topn=3",
            "explore?account=cat&account=puppy", "explore?account=follows:fan.example&account=dog",
            "explore?account=cat&min_followers=40", "explore?account=did:plc:gone", "explore?account=nobody"]
    run = subprocess.run(["node", "-e", ASK_WEBSITE, str(site), json.dumps(urls)],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    client = create_app(sv).test_client()
    for url, answer in zip(urls, json.loads(run.stdout), strict=True):
        expected = client.get("/" + url).json
        if "search" in url or "error" in expected:
            strip = lambda rows: rows if isinstance(rows, dict) else [r["key"] for r in rows]
            assert strip(answer) == strip(expected), url
            continue
        assert [r["key"] for r in answer["picked"]] == [r["key"] for r in expected["picked"]], url
        assert [r["key"] for r in answer["similar"]] == [r["key"] for r in expected["similar"]], url
        assert [r["similarity"] for r in answer["similar"]] == pytest.approx(
            [r["similarity"] for r in expected["similar"]], abs=0.01)
        assert np.allclose(answer["matrix"], expected["matrix"], atol=0.01)
        assert sorted(r["position"] for r in answer["similar"]) == list(range(len(answer["similar"])))
