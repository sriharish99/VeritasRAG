# Authentication and access control

VeritasRAG uses opaque bearer tokens to identify API callers. Each registered token has a `user` or `admin` role. The [API](../api/README.md#identify-the-caller-before-accessing-application-data) uses that identity to restrict endpoints and associate conversations with their owner; a Streamlit session ID only groups chats and does not authenticate a user.

## Create a credential

From the project root, create the required role using the existing backend container:

```powershell
docker compose exec fastapi-backend python scripts/create_api_key.py --role user
docker compose exec fastapi-backend python scripts/create_api_key.py --role admin
```

With project dependencies installed locally, the equivalent command is `python scripts/create_api_key.py --role user` or `--role admin`.

The script generates a `vr_` prefix followed by 32 hexadecimal characters using `secrets.token_hex(16)`. It saves the SHA-256 hash, role and creation time in SQLite and prints the raw credential once. Save that printed value: the stored hash cannot be used to recover it.

These are randomly generated API credentials rather than human-chosen passwords. Hashing permits lookup without retaining the bearer secret; it does not encrypt other database contents.

## Authenticate a request

Clients send the raw credential in the HTTP header:

```text
Authorization: Bearer <your-token>
```

[`require_principal()`](bearer.py#L30) checks the token format, hashes it and looks up the registered role. A successful check returns an immutable `Principal` containing the hash and role, without keeping the raw token in that object. Missing, malformed, unknown or unsupported credentials receive HTTP 401 with a bearer authentication challenge.

`GET /auth/me` lets the UI discover the validated role. It does not issue tokens or return their hashes. Tokens are checked on requests; there is no separate server login session or JWT claim payload to decode.

## Apply permissions and conversation ownership

The role dependencies express two endpoint policies:

| Dependency | Permitted callers |
|---|---|
| `require_user` | Both user and admin roles |
| `require_admin` | Admin role only; a valid user credential receives HTTP 403 |

Administrators can therefore use chat operations as well as document ingestion, maintenance and diagnostics without switching credentials. Standard and agent query modes are available to both authenticated roles at the API level.

Conversation ownership is checked separately using `Principal.token_hash`. Listing, reading, deleting or querying a conversation must match that owner. Admin status does not bypass this check, and two tokens with the same role are still different owners. A missing or inaccessible conversation is returned as not found rather than exposed to another caller.

The corpus itself is shared across authenticated callers. Document scope limits which evidence a conversation searches; it is not a per-document permission system. The database's internal helpers also permit trusted callers without an owner filter, so API routes must enforce ownership before passing conversation IDs into the pipeline.

## Scope and trade-offs

Opaque tokens keep this local application's authentication simple and avoid operating a separate identity service. The corresponding limits are no user registration or password recovery, no token expiry field, and no built-in token rotation or revocation endpoint. Removing a stored key prevents later authentication with it, but credential lifecycle management remains an administrative task.

Possession of the token grants its permissions. Deployments beyond localhost need protected transport such as HTTPS; bearer tokens are not encrypted by the authentication scheme itself. CORS settings govern browser origins and do not replace these checks.

The implementation is contained in [`bearer.py`](bearer.py), with credential creation in [`scripts/create_api_key.py`](../scripts/create_api_key.py) and persistence in the [database layer](../db/README.md#authentication-records-contain-hashes-not-bearer-tokens).
