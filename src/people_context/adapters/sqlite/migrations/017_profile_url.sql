ALTER TABLE person_contacts ADD COLUMN profile_url TEXT;
CREATE INDEX idx_person_contacts_profile_url ON person_contacts(profile_url);
