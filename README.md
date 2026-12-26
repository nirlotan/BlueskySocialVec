# Bluesky SocialVec

**Social embeddings of 205,269 popular Bluesky accounts, learned from who follows whom.**

**[Try it in your browser: bluesky-socialvec.vercel.app](https://bluesky-socialvec.vercel.app)**

[![The explorer, showing the accounts closest to The New York Times](docs/explorer.jpg)](https://bluesky-socialvec.vercel.app/?account=nytimes.com)

Accounts that are followed by the same people end up close together, the way words used in similar contexts do in
word embeddings. The vectors come only from the follow graph: no posts, bios or images are used.

This is the idea of [SocialVec](https://github.com/nirlotan/SocialVec) (Lotan & Minkov,
[*SocialVec: Social Entity Embeddings*](https://arxiv.org/abs/2111.03514)) applied to Bluesky instead of Twitter, with
new code. With it you can:

- find the accounts most similar to one account, or to several together;
- measure how similar two accounts are;
- represent **any** Bluesky user, popular or not, by the accounts they follow;
- place accounts on a scale between two others, such as two politicians;
- train classifiers of user traits from your own labelled examples.

## Contents

- [What is in this repository](#what-is-in-this-repository)
- [Installation](#installation)
- [Python library](#python-library)
- [Command line](#command-line)
- [Web explorer](#web-explorer)
- [HTTP API](#http-api)
- [Training a model](#training-a-model)
- [How it works](#how-it-works)
- [How good are the embeddings?](#how-good-are-the-embeddings)
- [Differences from the original SocialVec](#differences-from-the-original-socialvec)
- [Limits and responsible use](#limits-and-responsible-use)
- [Development](#development)
- [Citation](#citation)
- [License](#license)

## What is in this repository

| | |
|---|---|
| `src/bluesky_socialvec/` | The library, command line, HTTP API and web explorer |
| `src/bluesky_socialvec/training/` | Training: a follow database in, a model folder out |
| `config/training.yaml` | All training settings, with explanations |
| `run`, `explore`, `publish` (`.bat` and `.sh`) | Train, open the explorer, publish it as a website |
| `tests/` | Tests, on a small made-up network |

**The trained model and the follow data are not included.** The [website](https://bluesky-socialvec.vercel.app) uses
the trained model and needs no installation. The library, command line and local explorer need a model folder, which you
get by [training](#training-a-model) on a database of follows.

## Installation

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs a suitable Python (3.10 to 3.13).

```
git clone https://github.com/nirlotan/BlueskySocialVec.git
cd BlueskySocialVec
```

`uv run` and the scripts install what they need the first time. To use the library in another project:

```
pip install git+https://github.com/nirlotan/BlueskySocialVec.git
```

| Extra | Adds |
|---|---|
| `train` | PyTorch and PyYAML, to train embeddings |
| `api` | Flask, for the explorer and the HTTP API |
| `classifier` | scikit-learn, for trait classifiers |

**Where models are looked for:** the folder in the environment variable `BLUESKY_SOCIALVEC_HOME` if it is set;
otherwise `models/` in the current folder, then `models/` in this checkout. You can also give the path of a model folder. A
model folder is self-contained and can be copied anywhere:

| File | |
|---|---|
| `vectors.npy` | One row of 32-bit floats per account |
| `entities.parquet` | The accounts, in the same order: DID, handle, name, description, follower counts |
| `model.json` | The data, settings and quality of the model |
| `classifiers/` | Trait classifiers, if you trained any |

## Python library

```python
from bluesky_socialvec import SocialVec

sv = SocialVec()                     # the latest model; or a name, or a path to a model folder

sv["aoc.bsky.social"]                # 100-dimensional vector; also sv["aoc"] or sv["did:plc:..."]
"npr.org" in sv                      # is this account in the model?
sv.get_similar("nytimes.com", topn=5)
sv.get_similar(["xkcd.com", "esa.int"])         # similar to the average of several
sv.get_similar("npr.org", min_followers=500)    # hide accounts that few sampled users follow
sv.get_similarity("npr.org", "pbs.org")         # cosine similarity: 0.74
sv.search("astronom")                # find accounts by handle or name
```

`get_similar` returns a pandas DataFrame with `did`, `similarity`, `handle`, `sample_followers` (followers among the
sampled users), `name`, `description` and `followers` (on Bluesky).

| Method | Returns |
|---|---|
| `sv[account]`, `get_embeddings(account)` | The account's vector |
| `get_similar(entity, topn=10, min_followers=0)` | The closest accounts |
| `get_similarity(a, b)` | Cosine similarity of two accounts or vectors |
| `get_average_embeddings(accounts)` | Average vector, and how many of the accounts are in the model |
| `get_user_embedding(user)` | The same for the accounts `user` follows, looked up online |
| `get_orientation(entity, toward, away_from)` | Which of two anchors the entity is closer to |
| `search(text, topn=10)` | Accounts whose handle or name matches |
| `get_userid(handle)`, `get_handle(did)` | Handle to DID, and back |

### Any user

Somebody who isn't in the model can be represented by the accounts they follow:

```python
vector, count = sv.get_average_embeddings(["did:plc:...", "npr.org"])   # from a list you have
vector, count = sv.get_user_embedding("someone.bsky.social")            # looks up their follows online
sv.get_similar(vector)
```

The online lookup uses Bluesky's public API and needs no login.

### Which side an account leans to

This is the paper's political orientation score. It needs no labels, only two anchors:

```python
sv.get_orientation("newsmax.com", toward="jd-vance-1", away_from="barackobama")    # 0.33; > 0: closer to Vance
```

### Trait classifiers

The original library ships classifiers for age, gender, political leaning and so on. They were trained on labelled
Twitter users; there is no such data for Bluesky, so none is included. With labelled accounts of your own (a CSV with
the columns `account` and `label`, two classes), one command trains one:

```
uv run --extra classifier bluesky-socialvec train-classifier political labels.csv
uv run bluesky-socialvec predict political someone.bsky.social --user
```

In Python that is `sv.classifier.train(...)` and `sv.classifier.predict("political", vector)`. Classifiers are stored
inside the model they were trained on, and have to be trained again for a new one.

## Command line

```
uv run bluesky-socialvec similar nytimes.com -n 5
uv run bluesky-socialvec similarity npr.org nytimes.com
uv run bluesky-socialvec search astronomy
uv run bluesky-socialvec user someone.bsky.social
uv run bluesky-socialvec info
```

The first one prints:

```
 similarity             handle                name  sample_followers
   0.951347 washingtonpost.com The Washington Post             15528
   0.924190            cnn.com                 CNN             12299
   0.897077      bloomberg.com      Bloomberg News             10959
   0.886984    theguardian.com        The Guardian             17858
   0.886788       politico.com            Politico             12222
```

`--model NAME` uses another model, and `--help` after any command lists its options.

## Web explorer

`.\explore.bat` (Windows) or `./explore.sh` opens the explorer on your own computer with your latest model.

- Search for an account by name or handle to see its 10 (up to 100) most similar accounts, on a map and as a list.
- Select any of them to move there; the browser's Back button returns.
- Add more accounts to see how similar they are to each other, and who is closest to all of them together.
- For anybody who isn't in the model, choose "Use who ... follows": their follows are looked up on Bluesky.
- Hide little-followed accounts with "Followed in the sample by".
- The address keeps the chosen accounts, so any view can be shared as a link.

On the map, distance from the centre is the similarity score. The order around the circle only puts accounts that
resemble each other side by side.

### Publishing it as a website

`.\publish.bat` (or `./publish.sh`) puts the explorer with your latest model on [Vercel](https://vercel.com). Run it
again after training to update the site. It needs Node.js, and a Vercel account you sign in to once with
`npx vercel login`. For another host, `uv run bluesky-socialvec export-web FOLDER` writes the plain files.

There is no server: the model (about 27 MB) is downloaded to the visitor's browser and runs there. The vectors are
rounded to 8 bits, which changed scores by up to 0.004 in a comparison of 120 lookups with the Python library, and may
swap accounts that are nearly tied. Handles, names and vectors of the accounts in the model are public on such a site;
the sampled users' follow lists are not part of it.

## HTTP API

`uv run --extra api python -m bluesky_socialvec.api` serves:

| Request | |
|---|---|
| `GET /get_similar?input=&topn=` | Closest accounts |
| `GET /get_similarity?entity1=&entity2=` | Similarity of two accounts |
| `GET /get_embeddings?entity=` | An account's vector |
| `GET /get_userid?handle=`, `GET /get_handle?userid=` | Handle to DID, and back |
| `GET /info` | About the model |
| `POST /get_average_embeddings` `{"entity_list": [...]}` | Average vector of a list |
| `POST /predict` `{"classifier_name": ..., "entity": ...}` | Trait prediction |

It is meant for your own computer or network: there is no login or rate limit.

## Training a model

### 1. The follow database

Training reads a SQLite database holding the complete follow lists of a sample of users. Ours was made by a separate
collector, which isn't public. Any database with these tables works:

```sql
CREATE TABLE users (
    id            INTEGER PRIMARY KEY,   -- any number that fits in 32 bits
    did           TEXT NOT NULL UNIQUE,
    handle        TEXT NOT NULL,
    status        TEXT NOT NULL,         -- 'collected' if this user's follow list is in the database
    follows_count INTEGER                -- used by data.max_follows
);
CREATE TABLE follows (                   -- src follows dst; both are ids in users
    src INTEGER NOT NULL,
    dst INTEGER NOT NULL,
    PRIMARY KEY (src, dst)
) WITHOUT ROWID;
CREATE TABLE walk_visits (               -- only for data.users: walk
    id INTEGER PRIMARY KEY, user_id INTEGER, collected INTEGER
);
```

`users` needs a row for every account that is followed too, not only for the sampled users. Set the path in
[config/training.yaml](config/training.yaml) under `data.db`, or for one run with `--set data.db=PATH`.

### 2. Train

| Windows | Linux / macOS / Git Bash |
|---|---|
| `.\run.bat` | `./run.sh` |

That is also all it takes to train again when the data has grown. The command reads the database as it is at that moment
(read-only, so a collector may keep running), trains from scratch, measures the result, and saves it as
`models/<date-time>/`. The library then uses it by default. Older models stay, and can still be loaded by name. If the new
model scores below `output.min_auc` on the quality check, it is saved but the previous one stays the default.

A CUDA GPU is used if there is one. With 126,000 users and 75.3 million follows, training took under 5 minutes on a
TITAN V. The first run also looks up the names of all accounts in Bluesky's public API, about 5 minutes; they are kept
in `work/profiles.parquet` for 30 days. If the database is on a spinning disk and hasn't been read recently, add a
minute or two.

| Option | |
|---|---|
| `--name NAME` | Name the model instead of using the date and time. |
| `--set SECTION.KEY=VALUE` | Change a setting for this run, e.g. `--set corpus.min_followers=100`. Repeatable. |
| `--reuse-data NAME` | Skip reading the database: use the data prepared for run `NAME`. For trying other training settings. |
| `--clean` | Delete the run's prepared data (`work/NAME`) at the end. |

The settings to know:

- `data.users`: `all`, or `walk` to use only users found by the collector's random walks. Those stand for active
  Bluesky users at large, while our older seed crawl leans toward its seeds.
- `corpus.min_followers`: how many of the sampled users must follow an account for it to get an embedding (50). The
  paper used 350, for a sample 10 times larger. Raise it with more data, for a smaller and less noisy set.

## How it works

1. **Read** the follow lists of all collected users.
2. **Choose the accounts to embed:** those followed by at least 50 sampled users. The rest are dropped from the lists.
3. **Hold out** 2% of the users for the quality check.
4. **Train** with skip-gram and negative sampling, as in word2vec. A user's follow list takes the place of a sentence, but
   without order: two accounts are a pair when the same user follows both. The model learns to tell such pairs from random
   accounts, drawn by popularity. Very popular accounts are down-sampled, so they don't dominate.
5. **Evaluate** on the held-out users.
6. **Add** current handles, names and bios, and save the model.

## How good are the embeddings?

Every run keeps 2% of the users out of training. A fifth of each one's follows is hidden, the user is represented by
the average of the rest, and the hidden follows should be close to it. Current model: 26 December 2026, 125,563 users,
205,269 entities, 2,189 held-out users.

| | Model | Reference |
|---|---|---|
| A hidden follow scores above an equally popular account the user doesn't follow (AUC) | **0.87** | 0.50 by chance |
| Hidden follows found among the 100 closest accounts | **26.9%** | 12.4% suggesting the 100 most followed |

The paper's second experiment, `get_orientation` of news outlets, here between JD Vance and Barack Obama:

| Outlet | Score | | Outlet | Score |
|---|---|---|---|---|
| Mother Jones | -0.34 | | The Hill | -0.06 |
| MS NOW | -0.26 | | Wall Street Journal | -0.01 |
| NPR | -0.22 | | New York Post | +0.11 |
| New York Times | -0.14 | | National Review | +0.13 |
| CNN | -0.14 | | Fox News (bridged account) | +0.23 |
| Washington Post | -0.13 | | Newsmax | +0.33 |

The order is sensible, but this is an illustration and not a benchmark: it was not compared with survey data, and the
right-leaning outlets have few followers in the sample (72 to 346, against thousands for the others).

## Differences from the original SocialVec

| | Original | Here |
|---|---|---|
| Accounts | numeric Twitter IDs, usernames | DIDs, handles |
| Method | skip-gram with negative sampling | the same |
| Context | every pair of entities a user follows | partners drawn at random from the same list, every epoch |
| Negatives per pair | 20 in the paper, 5 in its published settings | 5 |
| Weight of a user | grows with the square of their follow list | proportional to their follow list |
| Trained with | gensim on a CPU, two weeks in the paper | PyTorch on a GPU |
| Quality check | separate experiments | on held-out users, in every run |

Following every pair, as in the paper, a user with 4,000 follows would count 200 times as much as one with 280.

## Limits and responsible use

- **The sample is not all of Bluesky.** Most users collected so far come from a seed crawl, which leans toward
  politically engaged, English-speaking, left-of-center users. Communities outside it are thinly covered.
- **Rare accounts are noisier.** Use `min_followers` in `get_similar` to hide them.
- **Similar means followed by the same people**, not that accounts agree, are alike or know each other.
- **Following is not endorsing**, and predictions about individual people can be wrong. Don't use them for decisions
  about a person.
- **Privacy.** A model holds accounts that at least `corpus.min_followers` sampled users follow, and nothing on who follows
  them. The working folder `work/` does hold the sampled users' follow lists, without names or ids. Git ignores both
  folders; don't publish `work/`.

## Development

```
uv run --all-extras pytest -n 3
```

The tests need neither the database, a GPU nor internet access. One of them checks that the website gives the same
answers as the Python library, and needs Node.js.

## Citation

The method comes from this paper:

```bibtex
@article{lotan2021socialvec,
  title   = {SocialVec: Social Entity Embeddings},
  author  = {Lotan, Nir and Minkov, Einat},
  journal = {arXiv preprint arXiv:2111.03514},
  year    = {2021}
}
```

## License

[MIT](LICENSE)
