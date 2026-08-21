# Upstream and License Notice

The source snapshot derives from the official RAINbow repository:

```text
https://github.com/happilee12/RAINbow.git
commit 4ef165fad77e675026958e16d9e516e523192a33
```

The upstream README identifies the project as MIT-licensed, but the referenced
root `LICENSE` file is absent from the frozen commit. Before public release,
confirm the current upstream license and preserve any required copyright and
license notices. The bundled LANA subtree has its own license and other
dependencies retain their respective terms.

The public code archive does not redistribute checkpoints, RAIN/DialNav
annotations, Matterport3D assets, CLIP features, or private audit data. The
separate private organizer weights archive contains the exact four
organizer-released RAINbow checkpoints and OpenAI CLIP ViT-B/16 used by the
submitted method,
solely to satisfy the challenge reproducibility request. Do not publish that
archive on GitHub. Recipients must preserve and comply with every upstream
license, data-use term, and challenge rule.
