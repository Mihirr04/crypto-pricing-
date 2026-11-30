"""code_version reads .git files directly: no git process, no lock, 'unknown' on failure."""
import subprocess

from src.collect import collector as c

SHA = "b8ab6c0" + "1" * 33
SHA2 = "0123abc" + "2" * 33


def make_repo(tmp_path, head: str, refs: dict | None = None, packed: str | None = None):
    git = tmp_path / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(head + "\n")
    for ref, sha in (refs or {}).items():
        (git / ref).parent.mkdir(parents=True, exist_ok=True)
        (git / ref).write_text(sha + "\n")
    if packed is not None:
        (git / "packed-refs").write_text(packed)
    return tmp_path


def test_loose_ref(tmp_path) -> None:
    repo = make_repo(tmp_path, "ref: refs/heads/main", {"refs/heads/main": SHA})
    assert c.code_version(repo) == "b8ab6c0"


def test_packed_ref_when_loose_missing(tmp_path) -> None:
    packed = ("# pack-refs with: peeled fully-peeled sorted\n"
              f"{SHA2} refs/heads/other\n{SHA} refs/heads/main\n^{SHA2}\n")
    repo = make_repo(tmp_path, "ref: refs/heads/main", packed=packed)
    assert c.code_version(repo) == "b8ab6c0"


def test_loose_ref_wins_over_stale_packed_ref(tmp_path) -> None:
    repo = make_repo(tmp_path, "ref: refs/heads/main", {"refs/heads/main": SHA},
                     packed=f"{SHA2} refs/heads/main\n")
    assert c.code_version(repo) == "b8ab6c0"  # git updates the loose file; packed may be older


def test_detached_head(tmp_path) -> None:
    assert c.code_version(make_repo(tmp_path, SHA2)) == "0123abc"


def test_linked_worktree(tmp_path) -> None:
    main = make_repo(tmp_path / "main", "ref: refs/heads/main", {"refs/heads/feature": SHA})
    wt_git = main / ".git" / "worktrees" / "wt"
    wt_git.mkdir(parents=True)
    (wt_git / "HEAD").write_text("ref: refs/heads/feature\n")
    (wt_git / "commondir").write_text("../..\n")
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {wt_git}\n")
    assert c.code_version(wt) == "b8ab6c0"


def test_failures_return_unknown(tmp_path) -> None:
    assert c.code_version(tmp_path / "no_repo") == "unknown"                                  # no .git
    assert c.code_version(make_repo(tmp_path / "a", "ref: refs/heads/main")) == "unknown"      # ref nowhere
    assert c.code_version(make_repo(tmp_path / "b", "ref: refs/heads/main",
                                    {"refs/heads/main": "not-a-hash"})) == "unknown"            # corrupt ref
    assert c.code_version(make_repo(tmp_path / "c", "")) == "unknown"                          # empty HEAD


def test_real_repo_without_spawning_git_or_writing(monkeypatch) -> None:
    def no_process(*a, **k):
        raise AssertionError("code_version must not start a process")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    git_dir = c.REPO_ROOT / ".git"
    before = {p.name: p.stat().st_mtime_ns for p in git_dir.iterdir()}
    v = c.code_version()
    assert v != "unknown" and len(v) == 7 and all(ch in "0123456789abcdef" for ch in v)
    assert not (git_dir / "index.lock").exists()
    after = {p.name: p.stat().st_mtime_ns for p in git_dir.iterdir()}
    assert before == after  # nothing created or modified inside .git
