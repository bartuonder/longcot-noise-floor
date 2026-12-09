"""The public switch: order, checks and undo, on a fake Hub."""

from types import SimpleNamespace

import pytest

from scripts import publish, visibility


class Hub:
    def __init__(self, tmp_path, *, private=True, card="card\n"):
        self.private, self.card, self.tmp, self.changes = private, card, tmp_path, []

    def repo_info(self, repo_id, repo_type):
        return SimpleNamespace(private=self.private)

    def hf_hub_download(self, repo_id, filename, repo_type):
        path = self.tmp / "remote.md"
        path.write_text(self.card, encoding="utf-8")
        return str(path)

    def update_repo_settings(self, repo_id, repo_type, private):
        self.changes.append((repo_id, repo_type, private))


@pytest.fixture
def staging(tmp_path):
    for repo_id, _ in visibility.plan():
        folder = tmp_path / "staging" / repo_id.split("/")[1]
        folder.mkdir(parents=True)
        (folder / "README.md").write_text("card\n", encoding="utf-8")
    return tmp_path / "staging"


def run(staging, tmp_path, *flags, site=True, **hub):
    api = Hub(tmp_path, **hub)
    args = ["--staging", str(staging), *flags]
    visibility.main(args, api=api, check_site=lambda url: site)
    return api


def test_plan_has_16_repositories_and_the_dataset_first():
    repositories = visibility.plan()
    assert len(repositories) == 16 and len({r for r, _ in repositories}) == 16
    assert repositories[0] == (publish.DATASET, "dataset")
    names = [r.split("/")[1] for r, _ in repositories]
    assert names[1].startswith("longcot-qwen2.5-0.5b-full") and "1.5b" in names[-1]


def test_dry_run_changes_nothing(staging, tmp_path, capsys):
    api = run(staging, tmp_path)
    assert not api.changes and "dry run" in capsys.readouterr().out


def test_public_needs_the_site_private_repositories_and_matching_cards(staging, tmp_path):
    with pytest.raises(SystemExit, match="not reachable"):
        run(staging, tmp_path, "--confirm", site=False)
    with pytest.raises(SystemExit, match="already public"):
        run(staging, tmp_path, "--confirm", private=False)
    with pytest.raises(SystemExit, match="differs"):
        run(staging, tmp_path, "--confirm", card="other\n")


def test_confirm_goes_public_in_order_and_revert_goes_back(staging, tmp_path):
    api = run(staging, tmp_path, "--confirm")
    assert [c[0] for c in api.changes] == [r for r, _ in visibility.plan()]
    assert all(private is False for *_, private in api.changes)
    back = run(staging, tmp_path, "--revert", "--confirm")
    assert len(back.changes) == 16 and all(private for *_, private in back.changes)
