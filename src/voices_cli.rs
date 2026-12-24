//! `voices` subcommand: inspect the built-in IP voice catalog.
//!
//! This never loads the checkpoint or a GPU backend, so it can be used from
//! scripts and UI autocomplete with millisecond latency.

use crate::voices::{self, Voice};
use anyhow::Result;
use clap::Args as ClapArgs;
use serde::Serialize;

#[derive(ClapArgs, Debug)]
#[command(rename_all = "snake_case")]
pub struct ListArgs {
    /// Substring filter over voice name, roles, description, scenes and emotion.
    #[arg(long)]
    pub query: Option<String>,
    /// Filter by language code (`zh` / `en`).
    #[arg(long)]
    pub lang: Option<String>,
    /// Filter by gender (`male` / `female`).
    #[arg(long)]
    pub gender: Option<String>,
    /// Emit the full catalog as JSON (machine-readable API).
    #[arg(long)]
    pub json: bool,
}

/// JSON envelope returned by `--json`, also reusable by an HTTP adapter.
#[derive(Serialize)]
struct CatalogResponse<'a> {
    source: &'static str,
    count: usize,
    voices: Vec<&'a Voice>,
}

/// Shared filter used by the CLI and the worker's `list_voices` command.
pub fn filter(query: Option<&str>, lang: Option<&str>, gender: Option<&str>) -> Vec<&'static Voice> {
    let lang = lang.map(str::trim).filter(|s| !s.is_empty());
    let gender = gender.map(str::trim).filter(|s| !s.is_empty());
    voices::search(query.unwrap_or(""))
        .into_iter()
        .filter(|v| lang.is_none_or(|l| v.language.eq_ignore_ascii_case(l)))
        .filter(|v| gender.is_none_or(|g| v.gender.as_deref().is_some_and(|vg| vg.eq_ignore_ascii_case(g))))
        .collect()
}

pub fn run(a: ListArgs) -> Result<()> {
    let list = filter(a.query.as_deref(), a.lang.as_deref(), a.gender.as_deref());
    if a.json {
        println!("{}", serde_json::to_string(&CatalogResponse {
            source: voices::CATALOG_SOURCE,
            count: list.len(),
            voices: list,
        })?);
        return Ok(());
    }
    println!("built-in IP voices: {} (source: {})", list.len(), voices::CATALOG_SOURCE);
    println!("{:<32} {:<4} {:<6} {:<6} description", "ip", "lang", "gender", "emotion");
    for v in &list {
        let desc = v.description.as_deref().or(v.roles.as_deref()).unwrap_or("");
        // Truncate to keep the table compact in a terminal.
        let desc: String = desc.chars().take(48).collect();
        println!(
            "{:<32} {:<4} {:<6} {:<6} {}",
            v.ip,
            v.language,
            v.gender.as_deref().unwrap_or("-"),
            v.emotion.as_deref().unwrap_or("-"),
            desc
        );
    }
    Ok(())
}
