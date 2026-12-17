CREATE TABLE person_contacts (
    person_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    kind TEXT NOT NULL,
    platform TEXT,
    external_id TEXT,
    username TEXT,
    username_normalized TEXT,
    display_name TEXT,
    phone TEXT,
    email TEXT,
    email_normalized TEXT,
    role TEXT,
    label TEXT,
    PRIMARY KEY (person_id, position)
);
CREATE INDEX idx_person_contacts_external ON person_contacts(kind, platform, external_id);
CREATE INDEX idx_person_contacts_username ON person_contacts(kind, platform, username);
CREATE INDEX idx_person_contacts_phone ON person_contacts(phone);
CREATE INDEX idx_person_contacts_email ON person_contacts(email);
CREATE INDEX idx_person_contacts_external_lookup ON person_contacts(external_id);
CREATE INDEX idx_person_contacts_username_lookup ON person_contacts(username_normalized);
CREATE INDEX idx_person_contacts_email_lookup ON person_contacts(email_normalized);
