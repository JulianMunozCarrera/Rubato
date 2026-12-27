-- Every table of the Rubato website. Safe to run again: it only adds what is missing.

create table if not exists users (
  id            uuid primary key default gen_random_uuid(),
  email         text not null unique check (email = lower(email) and length(email) <= 254),
  name          text not null check (length(name) between 1 and 60),
  password_hash text not null,
  created_at    timestamptz not null default now()
);

-- One row per browser that is signed in. We keep only a hash of the cookie, so
-- someone who steals this table still can't sign in as anyone.
create table if not exists sessions (
  token_hash bytea primary key,
  user_id    uuid not null references users on delete cascade,
  expires_at timestamptz not null
);
create index if not exists sessions_user on sessions (user_id);

-- Computers with the Rubato app that may add jams to an account.
create table if not exists devices (
  id           uuid primary key default gen_random_uuid(),
  user_id      uuid not null references users on delete cascade,
  name         text not null check (length(name) between 1 and 60),
  token_hash   bytea not null unique,
  created_at   timestamptz not null default now(),
  last_used_at timestamptz
);
create index if not exists devices_user on devices (user_id);

-- A connection that is waiting for you to press "Connect".
create table if not exists device_codes (
  secret_hash bytea primary key,
  user_code   text not null unique,
  device_name text not null,
  user_id     uuid references users on delete cascade,     -- filled in when you say yes
  expires_at  timestamptz not null
);

create table if not exists password_resets (
  token_hash bytea primary key,
  user_id    uuid not null references users on delete cascade,
  expires_at timestamptz not null
);

-- A summary of each jam. Never the sound itself.
create table if not exists jams (
  user_id    uuid not null references users on delete cascade,
  id         uuid not null,                                -- made by the app, so sending twice is harmless
  title      text not null check (length(title) between 1 and 80),
  style      text not null check (style in ('rock', 'half', 'funk', 'punk', 'song')),
  seconds    integer not null check (seconds between 1 and 86400),
  bpm        real check (bpm between 20 and 400),
  chords     text[] not null default '{}' check (cardinality(chords) <= 24),
  started_at timestamptz not null,
  primary key (user_id, id)
);
create index if not exists jams_newest on jams (user_id, started_at desc);

-- Counts tries, so nobody can guess passwords all day.
create table if not exists tries (
  key       text primary key,
  count     integer not null,
  resets_at timestamptz not null
);
