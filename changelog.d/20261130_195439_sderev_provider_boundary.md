Added
-----

* Select the request provider with `--provider` or a template or configuration
  setting. OpenAI is available in this release.
* Store keys per provider with `lmt key set --provider NAME` and
  `lmt key edit --provider NAME`. Requests fall back to `<PROVIDER>_API_KEY`
  when the selected stored key is missing or empty.

Changed
-------

* Forward unregistered model IDs to the selected provider for validation,
  subject to the existing OpenAI exclusions for CLI and composed requests.
