//! Decode the public M1 wire format for deployment; never accept hidden world state.
use crate::catalog::{CARDS, NOBLES};
use crate::game::{ActorObservation, Phase, PlayerView, ReserveView, EMPTY, OBS_SIZE};

pub fn decode(row: &[u8]) -> Result<ActorObservation, &'static str> {
    if row.len() != OBS_SIZE || !(2..=4).contains(&row[0]) || row[1] >= row[0] || row[3] > 1 {
        return Err("invalid observation header");
    }
    let n = row[0] as usize;
    let actor = row[1] as usize;
    let phase = match row[2] {
        0 => Phase::Main,
        1 => Phase::Discard,
        2 => Phase::Noble,
        _ => return Err("observation is not an active phase"),
    };
    let turns = u32::from_le_bytes(row[4..8].try_into().unwrap());
    if actor != turns as usize % n {
        return Err("actor/turn mismatch");
    }
    let mut known = [false; 90];
    let mut hidden = [0usize; 3];
    let mut mark_card = |id: u8, tier: Option<usize>| {
        let i = id as usize;
        if i >= CARDS.len() || known[i] || tier.is_some_and(|t| CARDS[i].tier as usize != t) {
            return Err("invalid or duplicate card");
        }
        known[i] = true;
        Ok(())
    };
    let board: [u8; 12] = row[22..34].try_into().unwrap();
    for (i, &id) in board.iter().enumerate() {
        if id != EMPTY {
            mark_card(id, Some(i / 4 + 1))?;
        } else if row[14 + i / 4] != 0 {
            return Err("empty board slot with nonempty deck");
        }
    }
    let mut seen_nobles = [false; 10];
    let mut mark_noble = |id: u8| {
        if id as usize >= NOBLES.len() || seen_nobles[id as usize] {
            return Err("invalid or duplicate noble");
        }
        seen_nobles[id as usize] = true;
        Ok(())
    };
    let nobles: [u8; 5] = row[17..22].try_into().unwrap();
    for &id in &nobles {
        if id != EMPTY {
            mark_noble(id)?;
        }
    }
    let bank: [u8; 6] = row[8..14].try_into().unwrap();
    let mut gems = bank.map(u16::from);
    let mut players = Vec::with_capacity(n);
    for seat in 0..n {
        let p = &row[34 + seat * 115..34 + (seat + 1) * 115];
        let held: [u8; 6] = p[..6].try_into().unwrap();
        let total: u16 = held.iter().map(|&v| u16::from(v)).sum();
        if (seat == actor && phase == Phase::Discard && !(11..=13).contains(&total))
            || ((seat != actor || phase != Phase::Discard) && total > 10)
        {
            return Err("invalid gem count for phase");
        }
        for (x, &v) in gems.iter_mut().zip(&held) {
            *x += u16::from(v);
        }
        let mut bought = Vec::new();
        for (i, &v) in p[13..103].iter().enumerate() {
            if v > 1 {
                return Err("invalid purchased membership");
            }
            if v == 1 {
                mark_card(i as u8, None)?;
                bought.push(i as u8);
            }
        }
        let mut reserved = [None; 3];
        for (i, slot) in reserved.iter_mut().enumerate() {
            let r = &p[103 + i * 3..106 + i * 3];
            if r[1] == 0 {
                if r != [EMPTY, 0, 0] {
                    return Err("invalid empty reserve");
                }
                continue;
            }
            if !(1..=3).contains(&r[1]) || r[2] > 1 {
                return Err("invalid reserve");
            }
            let blind = r[2] == 1;
            let id = if blind && seat != actor {
                if r[0] != EMPTY {
                    return Err("opponent hidden identity supplied");
                }
                hidden[r[1] as usize - 1] += 1;
                None
            } else {
                mark_card(r[0], Some(r[1] as usize))?;
                Some(r[0])
            };
            *slot = Some(ReserveView {
                id,
                tier: r[1],
                hidden: blind,
            });
        }
        let bits = u16::from_le_bytes(p[112..114].try_into().unwrap());
        if bits >> 10 != 0 {
            return Err("invalid noble membership");
        }
        let mut claimed = Vec::new();
        for i in 0..10 {
            if bits & (1 << i) != 0 {
                mark_noble(i)?;
                claimed.push(i);
            }
        }
        let player = PlayerView {
            gems: held,
            bought,
            nobles: claimed,
            reserved,
        };
        if player.bonuses() != p[6..11]
            || player.score() != p[11]
            || player.bought.len() != p[12] as usize
        {
            return Err("inconsistent player totals");
        }
        players.push(player);
    }
    let mut initial = [match n {
        2 => 4,
        3 => 5,
        _ => 7,
    }; 6];
    initial[5] = 5;
    if gems != initial || seen_nobles.iter().filter(|&&v| v).count() != n + 1 {
        return Err("inconsistent gem or noble inventory");
    }
    let deck_counts: [u8; 3] = row[14..17].try_into().unwrap();
    for (tier, &count) in deck_counts.iter().enumerate() {
        let unknown = CARDS
            .iter()
            .enumerate()
            .filter(|(i, c)| !known[*i] && c.tier as usize == tier + 1)
            .count();
        if unknown != count as usize + hidden[tier] {
            return Err("inconsistent deck inventory");
        }
    }
    let obs = ActorObservation {
        actor,
        phase,
        turns,
        final_round: row[3] == 1,
        bank,
        board,
        deck_counts,
        nobles,
        players,
    };
    if obs.encode() != row || obs.legal_actions().is_empty() {
        return Err("noncanonical observation or no legal action");
    }
    Ok(obs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::WorldState;

    #[test]
    fn roundtrip_public_observations() {
        for n in 2..=4 {
            let mut world = WorldState::new(n, 42);
            for _ in 0..150 {
                if world.done() {
                    break;
                }
                let obs = world.observation();
                let decoded = decode(&obs.encode()).unwrap();
                assert_eq!(decoded.encode(), obs.encode());
                assert_eq!(decoded.mask(), obs.mask());
                let action = crate::bots::l1(&obs, &mut crate::rng::Rng(7));
                world.apply_legal(action);
            }
        }
    }
}
