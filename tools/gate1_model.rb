module Gate1
  # Predicted speedups of 4 lanes of 4 rows (s4) and 2 lanes of 8 rows (s2)
  # over turn-taking at one context length, from times in ms and tokens per
  # round; host_share is the host's part of a 4-lane round.
  def self.predict(measured)
    v16, a4, a8, d, h, t1, y1, y4, y8 = %i[v16_no_att a4 a8 d h t1 y1 y4 y8].map { |key| measured.fetch(key).to_f }
    t4 = v16 + 4*a4 + 4*d + 4*h
    t2 = v16 + 2*a8 + 2*d + 2*h
    {s4: 4*y4*t1 / (y1*t4), s2: 2*y8*t1 / (y1*t2), host_share: 4*h / t4}
  end
end
