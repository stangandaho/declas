-- Number of users per country, for the world map on the website home page.
-- Returns only totals per country: no name, email or other personal data.
-- Paste into the Supabase SQL Editor and click Run. Safe to run again.

create or replace function public.country_stats()
returns table (country text, users bigint)
language sql
stable
security definer
set search_path = ''
as $$
  select country, count(*) as users
  from public.subscribers
  where coalesce(trim(country), '') <> ''
  group by country
  order by users desc;
$$;

revoke all on function public.country_stats() from public, authenticated;
grant execute on function public.country_stats() to anon;
