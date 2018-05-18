function init= getInitialPoint(lb,ub)
    init = lb;
    for i = 1 : length(lb)
        init(i) = random('unif',lb(i),ub(i));
    end
end

