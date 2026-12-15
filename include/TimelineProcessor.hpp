#pragma once
#include "Models.hpp"
#include <vector>
#include <string>

class TimelineProcessor {
private:
    int matchDuration = 0;
    std::array<ChampionMeta, 10> champions;
    std::array<std::vector<RawMovement>, 10> rawMovements;
    std::array<std::vector<DeathEvent>, 10> deathEvents;
    std::vector<Frame1FPS> timeline1FPS;

    // Hàm nội suy tuyến tính tọa độ cho 1 người chơi tại giây targetSec
    PlayerPos2D interpolatePlayer(int playerIndex, float targetSec) const;

public:
    TimelineProcessor() = default;

    // Đọc dữ liệu từ file JSON chuẩn (output của CLI parser)
    bool loadFromJson(const std::string& jsonFilePath);

    // Xử lý và nội suy toàn bộ trận đấu về chuẩn 1 FPS
    void build1FPSTimeline();

    // Xuất toàn bộ timeline 1 FPS của 10 người chơi ra JSON cho Minimap 2D viewer
    bool export1FPSToJson(const std::string& outputJsonPath) const;

    // Getters phục vụ cho Module GUI (OpenCV trên máy mạnh sau này)
    int getDuration() const { return matchDuration; }
    const std::array<ChampionMeta, 10>& getChampions() const { return champions; }
    const std::vector<Frame1FPS>& getTimeline() const { return timeline1FPS; }
};