-- Run once in Supabase: Dashboard → SQL Editor → paste → Run.
-- RLS is on with no policies, so only the service-role key (used by
-- scripts/upload_takes.py on your Mac) can read/write. Nothing is public.

create table if not exists takes (
  id          text primary key,      -- <session>/<participant>/<action>
  session     text,
  participant text,
  action      text,
  backend     text,                  -- trackpad | tekscan | mock
  num_frames  int,
  meta        jsonb,                 -- timestamps.json minus the per-frame lists
  created_at  timestamptz default now()
);

create table if not exists frames (
  take_id    text references takes(id) on delete cascade,
  cam        text,
  idx        int,
  image_path text,                   -- path inside the private 'frames' bucket
  t_cam_ns   bigint,
  t_force_ns bigint,
  force_g    real,                   -- training label
  primary key (take_id, cam, idx)
);

alter table takes  enable row level security;
alter table frames enable row level security;

insert into storage.buckets (id, name, public)
values ('frames', 'frames', false)
on conflict (id) do nothing;
