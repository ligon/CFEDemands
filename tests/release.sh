#!/usr/bin/env bash
# Exercise the real Make target, Poetry versioning and atomic pushes offline.
set -Eeuo pipefail
unset BUMP NOTES MAKEFLAGS MAKEOVERRIDES GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL=file
sandbox=$(mktemp -d)
export sandbox
echo "Release test directory: $sandbox"
trap 'echo "Test failed at line $LINENO" >&2; tail -20 "$sandbox/log" >&2' ERR
export real_poetry
real_poetry=$(command -v poetry)
mkdir -p "$sandbox/bin" "$sandbox/work/scripts"
cp Makefile "$sandbox/work/"
cp scripts/release.sh "$sandbox/work/scripts/"
export PATH="$sandbox/bin:$PATH"
cd "$sandbox/work"
git init -q --bare -b master ../origin
git init -q -b master
git config user.name 'Release test'
git config user.email 'test@example.org'
git remote add origin "$sandbox/origin"
mkdir cfe Empirics Files
echo 1.2.3 > cfe/VERSION
printf '[tool.poetry]\nname = "CFEDemands"\nversion = "1.2.3"\n' > pyproject.toml
touch Empirics/{cfe_estimation,regression}.org Files/input_files.org
printf '#!/bin/sh\necho "tangle $1" >> "$sandbox/calls"\n' > tangle.sh
chmod +x tangle.sh
git add .
git commit -qm initial
git push -q origin master
git tag unrelated
git -C ../origin tag v2.0.0 master
touch .tangle .test 'release notes.md'

cat > ../bin/poetry <<'EOF'
#!/bin/bash
echo "poetry $*" >> "$sandbox/calls"
case $1 in
    version) exec "$real_poetry" "$@" ;;
    install) exit 0 ;;
    run) [[ "$*" == "run pytest cfe/test/" && $FAIL != tests ]] ;;
    *) exit 1 ;;
esac
EOF
cat > ../bin/gh <<'EOF'
#!/bin/bash
set -eu
echo "gh $*" >> "$sandbox/calls"
tag=v$(cat cfe/VERSION)
case "$1 $2" in
    "repo view")
        printf '{"nameWithOwner":"ligon/CFEDemands","viewerPermission":"%s"}\n' "${ACCESS:-WRITE}" ;;
    "release list") cat "$sandbox/releases" ;;
    "release create")
        [[ $3 == "$tag" && "$*" == *"--verify-tag"* ]]
        [[ $(git -C ../origin rev-parse "$tag") == "$(git rev-parse HEAD)" ]]
        [[ $(git -C ../origin rev-parse master) == "$(git rev-parse HEAD)" ]]
        [[ "$*" != *"--notes-file"* || ${!#} == "release notes.md" ]]
        printf '[{"tagName":"%s","isDraft":false}]\n' "$tag" > "$sandbox/releases" ;;
    "run list")
        [[ "$*" == *"--workflow publish.yml --event release --branch $tag --commit $(git rev-parse HEAD)"* ]]
        [[ ${FAIL:-} == missing ]] && exit 0
        echo 123 ;;
    "run watch") [[ $3 == 123 && "$*" == *"--exit-status"* && ${FAIL:-} != watch ]] ;;
    *) exit 1 ;;
esac
EOF
cat > ../bin/curl <<'EOF'
#!/bin/bash
version=$(cat cfe/VERSION)
[[ "${!#}" == "https://pypi.org/pypi/CFEDemands/$version/json" ]] || exit 1
printf '{"info":{"version":"%s"},"urls":[{"packagetype":"bdist_wheel"},{"packagetype":"sdist","yanked":%s}]}\n' \
    "$version" "$([[ $FAIL == pypi ]] && echo true || echo false)"
EOF
printf '#!/bin/sh\nexit 0\n' > ../bin/sleep
chmod +x ../bin/*
echo '[]' > ../releases

reject() {
    local expected=$1
    shift
    if make release "$@" > ../log 2>&1; then
        echo "Unexpected success for $*" >&2
        exit 1
    fi
    grep -Fq "$expected" ../log
}

base=$(git rev-parse HEAD)
make -n release > ../log
[[ ! -e ../calls ]]
git switch -qc topic
reject 'Switch to master'
git switch -q master
git add 'release notes.md'
reject 'tracked changes'
git restore --staged 'release notes.md'
reject 'Cannot read notes' NOTES=missing
reject 'Expected a writable' ACCESS=READ
reject 'Tag v2.0.0 already exists' BUMP=major
echo '[{"tagName":"v1.2.4","isDraft":true}]' > ../releases
reject 'A draft for v1.2.4 exists'
echo '[]' > ../releases
reject 'poetry run pytest' FAIL=tests
grep -q 'tangle regression.org' ../calls
[[ $(git rev-parse HEAD) == "$base" && -z $(git tag -l v1.2.4) ]]
git diff --exit-code HEAD

# Reject just the tag. The branch must stay put and no release can be created.
printf '#!/bin/sh\ntest "$1" != refs/tags/v1.2.4 || test -f "$sandbox/allow"\n' > ../origin/hooks/update
chmod +x ../origin/hooks/update
reject 'BUMP=current'
sha=$(git rev-parse HEAD)
[[ $(git rev-parse v1.2.4) == "$sha" && $(git -C ../origin rev-parse master) == "$base" ]]
[[ $(<cfe/VERSION) == 1.2.4 && $(poetry version -s) == 1.2.4 ]]
grep -q 'poetry install --only-root' ../calls
[[ $(git diff --name-only "$base" HEAD) == $'cfe/VERSION\npyproject.toml' ]]
[[ $(<../releases) == '[]' ]]
touch ../allow
reject 'already tagged'
reject 'BUMP=current' BUMP=current NOTES='release notes.md' FAIL=watch
grep -q 'release create v1.2.4 .*--notes-file release notes.md' ../calls
reject 'No publish.yml run' BUMP=current FAIL=missing
reject 'PyPI does not yet show both files' BUMP=current FAIL=pypi
make release BUMP=current > ../log 2>&1
grep -q 'Verified wheel and sdist' ../log
[[ $(git rev-parse HEAD) == "$sha" && $(grep -c 'gh release create' ../calls) == 1 ]]
[[ -z $(git -C ../origin tag -l unrelated) ]]

git commit -qm 'More work' --allow-empty
reject 'does not point to HEAD' BUMP=current
make release BUMP=minor > ../log 2>&1
grep -q 'release create v1.3.0 .*--generate-notes' ../calls
[[ $(<cfe/VERSION) == 1.3.0 && $(poetry version -s) == 1.3.0 ]]
echo 'Release tests passed.'
