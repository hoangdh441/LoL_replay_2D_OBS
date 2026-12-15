#pragma once
#include <string>
#include <array>

struct RawMovement {
    float time;
    float x;
    float z;
};

struct DeathEvent {
    float deathTime;
    float respawnTime;
    float x;
    float z;
};

struct ChampionMeta {
    int id = 0;                 // 1..10
    int team = 100;             // 100 (Blue) hoặc 200 (Red)
    std::string champName = "Unknown";
};

struct PlayerPos2D {
    float x = 0.0f;
    float z = 0.0f;
};

struct Frame1FPS {
    int second = 0;
    std::array<PlayerPos2D, 10> players; // Index 0..9 tương ứng ID 1..10
};