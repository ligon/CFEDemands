#!/usr/bin/env bash
# Run from the repository root via make release.
set -euo pipefail
repo=ligon/CFEDemands

die() { echo "release: $*" >&2; exit 1; }

check_checkout() {
    [[ $(git branch --show-current) == master ]] || die "Switch to master first."
    local changes
    changes=$(git status --porcelain --untracked-files=no)
    [[ -z $changes ]] || die "Commit or set aside tracked changes first."
}

check_checkout
start=$(git rev-parse HEAD)
for tool in poetry gh curl jq; do
    command -v "$tool" >/dev/null || die "Missing $tool."
done
notes=(--generate-notes)
if [[ -n ${NOTES:-} ]]; then
    [[ -f $NOTES && -r $NOTES ]] || die "Cannot read notes file $NOTES."
    notes=(--notes-file "$NOTES")
fi

# Check the push destination, including any separate push URL.
origin=$(git remote get-url --push --all origin)
[[ $origin != *$'\n'* ]] || die "Expected a single push URL for origin."
dest=$(gh repo view "$origin" --json nameWithOwner,viewerPermission)
jq -e --arg repo "$repo" '.nameWithOwner == $repo and
    (.viewerPermission | IN("WRITE", "MAINTAIN", "ADMIN"))' <<<"$dest" >/dev/null ||
    die "Expected a writable $repo origin. Check git remote -v and gh auth status."

current=$(poetry version -s)
version=$current
if [[ $BUMP != current ]]; then
    version=$(poetry version -s --dry-run -- "$BUMP")
    [[ -n $version && $version != "$current" ]] || die "Expected a new version."
elif [[ $(<cfe/VERSION) != "$current" ]]; then
    die "Commit matching versions in pyproject.toml and cfe/VERSION first."
fi
tag=v$version
ref=refs/tags/$tag
remote=$(git ls-remote --refs "$origin" refs/heads/master "$ref" "refs/tags/v$current")
remote_sha() { awk -v ref="$1" '$2 == ref {print $1}' <<<"$remote"; }
git merge-base --is-ancestor "$(remote_sha refs/heads/master)" "$start" ||
    die "Update master from origin before releasing."
remote_tag=$(remote_sha "$ref")
local_tag=$(git rev-parse --verify -q "$ref" || true)
if [[ $BUMP != current ]]; then
    [[ -z $(git tag --points-at HEAD -l "v$current") &&
       $(remote_sha "refs/tags/v$current") != "$start" ]] ||
        die "HEAD is already tagged v$current. Use make release BUMP=current to resume."
    [[ -z $local_tag && -z $remote_tag ]] || die "Tag $tag already exists."
else
    [[ -z $local_tag || $(git rev-parse "$ref^{commit}") == "$start" ]] ||
        die "Local $tag does not point to HEAD."
    [[ -z $remote_tag || $remote_tag == "${local_tag:-$start}" ]] ||
        die "Origin has a different $tag."
fi

# A retry can start after the push or after publication of the GitHub Release.
draft=$(gh release list --repo "$repo" --json tagName,isDraft |
    jq -r --arg tag "$tag" '.[] | select(.tagName == $tag) | .isDraft')
[[ $draft != true ]] || die "A draft for $tag exists. Review it on GitHub before resuming."

echo "Testing $start for $tag"
make -B tangle
poetry install
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make -W .tangle test
check_checkout
[[ $(git rev-parse HEAD) == "$start" ]] || die "HEAD changed during tests."

if [[ $BUMP != current ]]; then
    [[ $(poetry version -s -- "$version") == "$version" ]] || die "Version bump failed."
    printf '%s\n' "$version" > cfe/VERSION
    git commit --only -m "Bump version to $version" -- pyproject.toml cfe/VERSION
fi
sha=$(git rev-parse HEAD)
trap 'echo "To resume $tag at $sha, use make release BUMP=current with the same notes." >&2' ERR
check_checkout
[[ $(poetry version -s) == "$version" && $(<cfe/VERSION) == "$version" ]] ||
    die "The committed version does not match $tag."
if [[ -z $local_tag ]]; then
    git tag "$tag" "$sha"
fi
if [[ $BUMP != current ]]; then
    # cfe.__version__ reads installed metadata, which the bump leaves unchanged.
    poetry install --only-root
fi
tag_object=$(git rev-parse "$ref")
[[ $(git rev-parse "$tag_object^{commit}") == "$sha" ]] || die "Tag $tag changed."
git push --atomic --no-follow-tags origin "$sha:refs/heads/master" "$tag_object:$ref"

if [[ $draft == false ]]; then
    echo "GitHub Release $tag already exists."
else
    if [[ $version =~ (a|b|rc|dev)[0-9]+ ]]; then notes+=(--prerelease); fi
    gh release create "$tag" --repo "$repo" --verify-tag --title "$tag" "${notes[@]}"
fi

# The release event starts publish.yml asynchronously. Ignore manual builds.
for attempt in {1..24}; do
    run=$(gh run list --repo "$repo" --workflow publish.yml --event release \
        --branch "$tag" --commit "$sha" --limit 1 --json databaseId --jq '.[0].databaseId // empty')
    [[ -n $run ]] && break
    sleep 5
done
[[ -n $run ]] || die "No publish.yml run found for $tag. Check Actions and resume with BUMP=current."
echo "https://github.com/$repo/actions/runs/$run"
gh run watch "$run" --repo "$repo" --exit-status

for attempt in {1..12}; do
    if curl -fsS --max-time 10 "https://pypi.org/pypi/CFEDemands/$version/json" |
        jq -e --arg v "$version" '.info.version == $v and
            ([.urls[] | select(.yanked != true) | .packagetype] | contains(["bdist_wheel", "sdist"]))' >/dev/null
    then
        echo "Verified wheel and sdist at https://pypi.org/project/CFEDemands/$version/"
        exit 0
    fi
    sleep 5
done
die "PyPI does not yet show both files for $tag. Recheck with make release BUMP=current."
