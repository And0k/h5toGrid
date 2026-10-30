# Documentation Authoring Contract

meta_finder follows the tcm documentation authoring contract:

- [tcm Documentation Authoring Contract](../../../tcm/docs/project_developer_guide/doc_authoring.md)

Do not restate its math, code, link, image, browsable-file-class, or self-check
rules here; this page only records meta_finder-specific entry points.

## meta_finder-specific notes

- Russian docs use the `_Ru` suffix (for example, `getting_started_Ru.md`); the
  Russian repository entry point is `readme_Ru.md` at `oceano/meta_finder/`.
- From Russian docs, link only to `_Ru` versions when they exist. When no `_Ru`
  version exists, link to the English doc without any language annotation.
- Sibling-project links traverse to the repository root, for example
  `../../../tcm/docs/reference/io_formats.md`.
- Verify each changed page through the
  [tcm self-check](../../../tcm/docs/project_developer_guide/doc_authoring.md#self-check).
