#include "api.h"

m::Observation step(Image interleaved, Image planar) noexcept {
  const auto [height, width, channels] = interleaved.extents;
  auto result = orient(interleaved, planar, height, width, channels);
  if (!result || result.publication_count() != 1 || result.observation_count() != 1)
    return {};
  // The observation owns its snapshot even after result dies.
  return result.observation(0);
}
