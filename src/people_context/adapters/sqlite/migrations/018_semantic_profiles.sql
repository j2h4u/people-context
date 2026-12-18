-- Derived profile state can be removed without changing primary records.
CREATE TABLE semantic_profile_schema (previous_version INTEGER NOT NULL);
INSERT INTO semantic_profile_schema SELECT user_version FROM pragma_user_version;
CREATE TABLE semantic_profiles (
    profile TEXT PRIMARY KEY,
    table_name TEXT NOT NULL UNIQUE,
    model_id TEXT NOT NULL,
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    projection TEXT NOT NULL,
    dirty INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE semantic_profile_records (
    profile TEXT NOT NULL REFERENCES semantic_profiles(profile) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    person_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    PRIMARY KEY (profile, kind, entity_id)
);
CREATE TABLE semantic_profile_pending (
    profile TEXT NOT NULL REFERENCES semantic_profiles(profile) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    PRIMARY KEY (profile, kind, entity_id)
);
INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection)
SELECT 'legacy', 'semantic_vectors', json_extract(model.value_json, '$'),
       json_extract(dimension.value_json, '$'), 'legacy-v1'
FROM user_preferences model, user_preferences dimension
WHERE model.key = 'semantic_embedding_model_id'
  AND dimension.key = 'semantic_embedding_dimension'
  AND EXISTS (SELECT 1 FROM sqlite_master WHERE name = 'semantic_vectors' AND type = 'table');
